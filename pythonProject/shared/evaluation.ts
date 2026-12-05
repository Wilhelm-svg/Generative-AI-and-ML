/**
 * Shared Evaluation Framework — RAGAS-style metrics + LLM-as-judge
 * Covers: groundedness, answer relevance, precision@k, recall@k, hallucination detection
 *
 * A judge that could not produce a verdict says so. Earlier versions mapped every
 * failure to a plausible-looking value (0.5, or "not hallucinated"), which put
 * invented scores into the averages and turned an outage of the judge into a
 * clean bill of health for the system being judged. A failed verdict is now
 * `null` and is stored as NULL, which SQL averages skip.
 */

import { getDbAsync } from "./db.js";

const GROQ_BASE = "https://api.groq.com/openai/v1";

// ── LLM Judge ─────────────────────────────────────────────────────────────

async function llmJudge(prompt: string, apiKey: string): Promise<string> {
  const res = await fetch(`${GROQ_BASE}/chat/completions`, {
    method: "POST",
    headers: { "Content-Type": "application/json", Authorization: `Bearer ${apiKey}` },
    body: JSON.stringify({
      // Small model: evaluation runs on every response, so it must stay cheap.
      // `||` not `??`: compose passes an absent variable through as "", and an
      // empty model name is rejected by the provider.
      model: process.env.EVAL_MODEL?.trim() || "openai/gpt-oss-20b",
      messages: [{ role: "user", content: prompt }],
      temperature: 0,
      // gpt-oss is a reasoning model and Groq counts its reasoning tokens as
      // output (https://console.groq.com/docs/reasoning), so 256 could be spent
      // entirely on reasoning and leave an empty or truncated verdict.
      // `max_tokens` is deprecated in favour of `max_completion_tokens`
      // (https://console.groq.com/docs/api-reference#chat-create).
      max_completion_tokens: 1024,
    }),
  });
  if (!res.ok) throw new Error(`LLM judge failed: ${res.status}`);
  const data = (await res.json()) as {
    choices?: { message?: { content?: string }; finish_reason?: string }[];
  };
  const choice = data.choices?.[0];
  // `length` means the token limit cut the verdict off; parsing a prefix of it
  // would score a half-written answer.
  if (choice?.finish_reason === "length") throw new Error("LLM judge output was truncated");
  const content = choice?.message?.content?.trim();
  if (!content) throw new Error("LLM judge returned no content");
  return content;
}

/** Pull the first JSON object out of the judge's reply. */
function parseJudgeObject(raw: string): Record<string, unknown> {
  const parsed: unknown = JSON.parse(raw.match(/\{[\s\S]*\}/)?.[0] ?? "{}");
  if (parsed === null || typeof parsed !== "object")
    throw new Error("judge reply is not an object");
  return parsed as Record<string, unknown>;
}

/** A score is usable only if the judge actually supplied a number. */
function clampScore(value: unknown): number {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new Error("judge reply has no numeric score");
  }
  return Math.min(1, Math.max(0, value));
}

export interface JudgeScore {
  /** `null` when the judge failed; never a stand-in value. */
  score: number | null;
  reasoning: string;
  judgeFailed: boolean;
}

async function judgeScore(prompt: string, apiKey: string): Promise<JudgeScore> {
  try {
    const parsed = parseJudgeObject(await llmJudge(prompt, apiKey));
    return {
      score: clampScore(parsed.score),
      reasoning: typeof parsed.reasoning === "string" ? parsed.reasoning : "",
      judgeFailed: false,
    };
  } catch {
    return { score: null, reasoning: "Evaluation failed", judgeFailed: true };
  }
}

// ── Groundedness Score ────────────────────────────────────────────────────
// Measures: does the answer only contain claims supported by the context?

export async function scoreGroundedness(
  question: string,
  answer: string,
  context: string,
  apiKey: string,
): Promise<JudgeScore> {
  const prompt = `You are an evaluation judge. Score the groundedness of an answer.

QUESTION: ${question}
CONTEXT: ${context.slice(0, 2000)}
ANSWER: ${answer}

Groundedness measures whether every claim in the answer is supported by the context.
Score from 0.0 to 1.0 where:
- 1.0 = all claims fully supported by context
- 0.5 = some claims supported, some not
- 0.0 = answer contradicts or ignores context

Respond with JSON only: {"score": 0.0-1.0, "reasoning": "brief explanation"}`;

  return judgeScore(prompt, apiKey);
}

// ── Answer Relevance Score ────────────────────────────────────────────────
// Measures: does the answer actually address the question?

export async function scoreAnswerRelevance(
  question: string,
  answer: string,
  apiKey: string,
): Promise<JudgeScore> {
  const prompt = `You are an evaluation judge. Score how relevant this answer is to the question.

QUESTION: ${question}
ANSWER: ${answer}

Score from 0.0 to 1.0 where:
- 1.0 = answer directly and completely addresses the question
- 0.5 = answer partially addresses the question
- 0.0 = answer is off-topic or doesn't address the question

Respond with JSON only: {"score": 0.0-1.0, "reasoning": "brief explanation"}`;

  return judgeScore(prompt, apiKey);
}

// ── Hallucination Detection ───────────────────────────────────────────────

export async function detectHallucination(
  answer: string,
  context: string,
  apiKey: string,
): Promise<{
  /** `null` when the judge failed: "could not check" is not "checked and clean". */
  hallucinated: boolean | null;
  confidence: number | null;
  reasoning: string;
  judgeFailed: boolean;
}> {
  const prompt = `You are a fact-checking judge. Determine if this answer contains hallucinations.

CONTEXT (ground truth): ${context.slice(0, 2000)}
ANSWER: ${answer}

A hallucination is any claim in the answer that:
1. Contradicts the context
2. Introduces facts not present in the context
3. Makes up specific details (names, numbers, dates) not in the context

Respond with JSON only: {"hallucinated": true/false, "confidence": 0.0-1.0, "reasoning": "brief explanation"}`;

  try {
    const parsed = parseJudgeObject(await llmJudge(prompt, apiKey));
    if (typeof parsed.hallucinated !== "boolean") {
      throw new Error("judge reply has no boolean verdict");
    }
    return {
      hallucinated: parsed.hallucinated,
      confidence:
        typeof parsed.confidence === "number" && Number.isFinite(parsed.confidence)
          ? Math.min(1, Math.max(0, parsed.confidence))
          : null,
      reasoning: typeof parsed.reasoning === "string" ? parsed.reasoning : "",
      judgeFailed: false,
    };
  } catch {
    return {
      hallucinated: null,
      confidence: null,
      reasoning: "Evaluation failed",
      judgeFailed: true,
    };
  }
}

// ── Retrieval Metrics ─────────────────────────────────────────────────────

export function precisionAtK(retrieved: string[], relevant: string[], k: number): number {
  const topK = retrieved.slice(0, k);
  const hits = topK.filter((id) => relevant.includes(id)).length;
  return hits / k;
}

export function recallAtK(retrieved: string[], relevant: string[], k: number): number {
  if (relevant.length === 0) return 0;
  const topK = retrieved.slice(0, k);
  const hits = topK.filter((id) => relevant.includes(id)).length;
  return hits / relevant.length;
}

// ── Full RAG Evaluation ───────────────────────────────────────────────────

export interface RAGEvalResult {
  groundedness: number | null;
  answerRelevance: number | null;
  hallucinated: boolean | null;
  hallucinationConfidence: number | null;
  /** True when any of the three judge calls failed, so the row is incomplete. */
  judgeFailed: boolean;
  reasoning: {
    groundedness: string;
    answerRelevance: string;
    hallucination: string;
  };
}

export async function evaluateRAG(
  question: string,
  answer: string,
  context: string,
  apiKey: string,
): Promise<RAGEvalResult> {
  const [groundedness, relevance, hallucination] = await Promise.all([
    scoreGroundedness(question, answer, context, apiKey),
    scoreAnswerRelevance(question, answer, apiKey),
    detectHallucination(answer, context, apiKey),
  ]);

  return {
    groundedness: groundedness.score,
    answerRelevance: relevance.score,
    hallucinated: hallucination.hallucinated,
    hallucinationConfidence: hallucination.confidence,
    judgeFailed: groundedness.judgeFailed || relevance.judgeFailed || hallucination.judgeFailed,
    reasoning: {
      groundedness: groundedness.reasoning,
      answerRelevance: relevance.reasoning,
      hallucination: hallucination.reasoning,
    },
  };
}

// ── Persist Evaluation Results ────────────────────────────────────────────

export async function saveEvalResult(
  project: string,
  evalType: string,
  query: string,
  response: string,
  result: Partial<RAGEvalResult>,
  queryId?: string,
): Promise<void> {
  try {
    const db = await getDbAsync();
    await db.query(
      `INSERT INTO eval_results
         (project, eval_type, query_id, query, response, groundedness, answer_relevance, hallucination, judge_reasoning)
       VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9)`,
      [
        project,
        evalType,
        queryId ?? null,
        query,
        response,
        result.groundedness ?? null,
        result.answerRelevance ?? null,
        result.hallucinated ?? null,
        // The schema has no judge_failed column, so the flag rides in the JSON
        // beside the reasoning. The scores themselves are NULL for a failed call.
        JSON.stringify({ ...(result.reasoning ?? {}), judge_failed: result.judgeFailed ?? false }),
      ],
    );
  } catch (error) {
    console.error("[eval] Failed to save eval result:", (error as Error).message);
  }
}

// ── Get Evaluation Summary ────────────────────────────────────────────────

/**
 * Which rows a summary covers.
 *
 * Without a scope the summary is every row ever written for the project, so a
 * run's figures are diluted by earlier runs and by older code. `queryIdPrefix`
 * selects the rows whose `query_id` (the request id of the scored call) starts
 * with the prefix; a caller that chooses its own request ids can therefore ask
 * about exactly its own run.
 */
export interface EvalScope {
  queryIdPrefix?: string;
}

export interface EvalSummary {
  total_evals: number;
  /** Rows where every judge verdict is present. Averages and rates use these. */
  judged_evals: number;
  /** Rows with at least one missing verdict; excluded from the figures below. */
  judge_failed_evals: number;
  avg_groundedness: string | null;
  avg_answer_relevance: string | null;
  hallucination_count: number;
  /** Hallucinated rows over rows with a hallucination verdict, not over all rows. */
  hallucination_rate_pct: string | null;
}

export async function getEvalSummary(project: string, scope: EvalScope = {}): Promise<EvalSummary> {
  const db = await getDbAsync();
  const result = await db.query(
    `SELECT
       COUNT(*)::int                          AS total_evals,
       COUNT(*) FILTER (WHERE groundedness IS NOT NULL
                          AND answer_relevance IS NOT NULL
                          AND hallucination IS NOT NULL)::int AS judged_evals,
       COUNT(*) FILTER (WHERE groundedness IS NULL
                           OR answer_relevance IS NULL
                           OR hallucination IS NULL)::int      AS judge_failed_evals,
       AVG(groundedness)::numeric(4,3)        AS avg_groundedness,
       AVG(answer_relevance)::numeric(4,3)    AS avg_answer_relevance,
       COUNT(*) FILTER (WHERE hallucination)::int AS hallucination_count,
       ROUND(100.0 * COUNT(*) FILTER (WHERE hallucination)
             / NULLIF(COUNT(hallucination),0), 1) AS hallucination_rate_pct
     FROM eval_results
     WHERE project = $1
       AND ($2::text IS NULL OR starts_with(query_id, $2))`,
    [project, scope.queryIdPrefix ?? null],
  );
  return result.rows[0] as EvalSummary;
}

export interface EvalRow {
  query_id: string;
  /** True when every judge verdict is present. */
  judged: boolean;
  hallucinated: boolean | null;
}

/** Most rows one call returns; a run is a few dozen, so this only bounds a bad scope. */
const MAX_EVAL_ROWS = 2000;

/** Per-request verdicts within a scope, for callers that must join them to their own records. */
export async function getEvalRows(project: string, scope: EvalScope = {}): Promise<EvalRow[]> {
  const db = await getDbAsync();
  const result = await db.query(
    `SELECT query_id,
            (groundedness IS NOT NULL AND answer_relevance IS NOT NULL
             AND hallucination IS NOT NULL) AS judged,
            hallucination AS hallucinated
     FROM eval_results
     WHERE project = $1
       AND query_id IS NOT NULL
       AND ($2::text IS NULL OR starts_with(query_id, $2))
     ORDER BY created_at DESC
     LIMIT $3`,
    [project, scope.queryIdPrefix ?? null, MAX_EVAL_ROWS],
  );
  return result.rows as EvalRow[];
}
