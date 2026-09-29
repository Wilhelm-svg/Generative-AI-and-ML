/**
 * Retrieval and answer-quality evaluation harness.
 *
 * Runs a labelled query set against a live instance and reports metrics that
 * can be reproduced by anyone with the repository. The point is that the
 * numbers in the README are measured rather than asserted: re-run this and you
 * get your own figures for your own corpus and model.
 *
 *   docker compose up -d
 *   node scripts/evaluate.mjs                     # against localhost:4002
 *   BASE_URL=http://host:4002 node scripts/evaluate.mjs
 *
 * Metrics
 *   precision@k  relevant documents retrieved / k        (answerable queries)
 *   recall@k     relevant documents retrieved / relevant (answerable queries)
 *   refusal rate share of unanswerable queries correctly declined
 *   groundedness LLM-as-judge, is every claim supported by the context
 *
 * Unanswerable queries are scored separately: a system that answers them is
 * hallucinating, and averaging them into precision would disguise that.
 */

import { readFileSync, writeFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import path from "node:path";

const BASE = process.env.BASE_URL ?? "http://localhost:4002";
const REPORT_PATH = process.env.EVAL_REPORT ?? "/tmp/eval-report.md";
const TOP_K = 5;

// Always leave a readable artefact, including on failure: a harness that dies
// silently is worse than no harness.
process.on("uncaughtException", (error) => {
  writeFileSync(REPORT_PATH, `EVALUATION FAILED\n\n${String(error?.stack ?? error)}\n`, "utf-8");
  console.error(error);
  process.exit(1);
});
process.on("unhandledRejection", (error) => {
  writeFileSync(REPORT_PATH, `EVALUATION FAILED\n\n${String(error?.stack ?? error)}\n`, "utf-8");
  console.error(error);
  process.exit(1);
});
const here = path.dirname(fileURLToPath(import.meta.url));
const fixture = JSON.parse(
  readFileSync(path.join(here, "..", "tests", "fixtures", "eval-set.json"), "utf-8"),
);

const report = [];
const emit = (line) => {
  report.push(line);
  console.log(line);
};

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

/**
 * Pacing between queries.
 *
 * Each `/chat` costs two upstream calls — the answer plus the background judge —
 * so a 30-query run issues 60. On a free tier that reliably trips the provider's
 * rate limit. Pacing keeps a full run completable; raise it if your tier is
 * tighter, set it to 0 if you have headroom.
 */
const DELAY_MS = Number(process.env.EVAL_DELAY_MS ?? 700);

/** Attempts per request before giving up on a rate limit. */
const MAX_ATTEMPTS = 6;

const request = async (method, endpoint, body, token) => {
  let lastError;

  for (let attempt = 1; attempt <= MAX_ATTEMPTS; attempt++) {
    const response = await fetch(BASE + endpoint, {
      method,
      headers: {
        ...(body ? { "Content-Type": "application/json" } : {}),
        ...(token ? { Authorization: `Bearer ${token}` } : {}),
      },
      ...(body ? { body: JSON.stringify(body) } : {}),
    });
    const text = await response.text();

    if (response.ok) return JSON.parse(text);

    lastError = new Error(`${method} ${endpoint} -> ${response.status} ${text}`);

    // A rate limit is the one failure worth waiting out: the run is valid, the
    // provider is just asking us to slow down. Anything else is a real defect
    // and should surface immediately rather than being retried into a timeout.
    const rateLimited = response.status === 429 || response.status === 503;
    if (!rateLimited || attempt === MAX_ATTEMPTS) throw lastError;

    const backoff = Math.min(2 ** attempt * 500, 16_000);
    console.log(`  … ${response.status} on ${endpoint}, retrying in ${backoff}ms`);
    await sleep(backoff);
  }

  throw lastError;
};

// A dedicated identity per run keeps repeated runs from scoring each other's
// documents, which would silently inflate recall.
const userId = `eval-${Date.now()}`;
const { token } = await request("POST", "/token", { userId, role: "admin" });

for (const document of fixture.documents) {
  await request("POST", "/ingest", { ...document, chunkStrategy: "paragraph" }, token);
}

const answerable = [];
const unanswerable = [];

for (const testCase of fixture.queries) {
  if (DELAY_MS > 0) await sleep(DELAY_MS);
  const response = await request("POST", "/chat", { message: testCase.question }, token);
  const retrieved = [...new Set(response.citations.map((c) => c.documentName))];
  const declined = response.citations.length === 0;

  if (testCase.relevant.length === 0) {
    unanswerable.push({ ...testCase, declined });
    continue;
  }

  const hits = retrieved.filter((name) => testCase.relevant.includes(name)).length;
  answerable.push({
    ...testCase,
    retrieved,
    // Precision is over citation slots actually returned, capped at k.
    precision: hits / Math.min(Math.max(response.citations.length, 1), TOP_K),
    recall: hits / testCase.relevant.length,
    answer: response.answer,
  });
}

const mean = (values) => (values.length === 0 ? 0 : values.reduce((a, b) => a + b, 0) / values.length);
const pct = (value) => `${(value * 100).toFixed(1)}%`;

const precision = mean(answerable.map((r) => r.precision));
const recall = mean(answerable.map((r) => r.recall));
const refusalRate = mean(unanswerable.map((r) => (r.declined ? 1 : 0)));

// Judge scores are written asynchronously by the service; give them a moment.
await new Promise((resolve) => setTimeout(resolve, 15000));
// Both calls are authenticated: latency, spend and judge scores are admin-only,
// and /status omits its operational section entirely for an anonymous caller.
const status = await request("GET", "/status", undefined, token);
const evaluation = await request("GET", "/eval", undefined, token);

emit("");
emit(`# RAG evaluation — ${new Date().toISOString()}`);
emit("");
emit(`Model: \`${status.model}\`   Embeddings: \`${status.embeddingProvider}\` (${status.embeddingDimensions}d)`);
emit(`Corpus: ${fixture.documents.length} documents, ${status.corpus.chunks} chunks indexed`);
emit(`Queries: ${answerable.length} answerable, ${unanswerable.length} unanswerable`);
emit("");
emit("| Metric | Score |");
emit("|---|---|");
emit(`| Precision@${TOP_K} | ${precision.toFixed(3)} |`);
emit(`| Recall@${TOP_K} | ${recall.toFixed(3)} |`);
emit(`| Correct refusal rate | ${pct(refusalRate)} (${unanswerable.filter((r) => r.declined).length}/${unanswerable.length}) |`);
emit(`| Groundedness (LLM judge) | ${evaluation.evaluation.avg_groundedness ?? "n/a"} |`);
emit(`| Answer relevance (LLM judge) | ${evaluation.evaluation.avg_answer_relevance ?? "n/a"} |`);
emit(`| Hallucination rate | ${evaluation.evaluation.hallucination_rate_pct ?? "n/a"}% |`);
emit(`| p95 latency | ${status.observability.p95_latency_ms} ms |`);
emit(`| Total cost | $${status.observability.total_cost_usd} |`);
emit("");

const misses = answerable.filter((r) => r.recall < 1);
if (misses.length > 0) {
  emit("## Retrieval misses");
  emit("");
  for (const miss of misses) {
    emit(`- "${miss.question}" — expected ${miss.relevant.join(", ")}, got ${miss.retrieved.join(", ") || "nothing"}`);
  }
  emit("");
}

const wrongAnswers = unanswerable.filter((r) => !r.declined);
if (wrongAnswers.length > 0) {
  emit("## Answered despite having no supporting document");
  emit("");
  for (const item of wrongAnswers) emit(`- "${item.question}"`);
  emit("");
}

writeFileSync(REPORT_PATH, report.join("\n") + "\n", "utf-8");

// Non-zero exit on a clear quality regression makes this usable as a gate.
const failed = recall < 0.8 || refusalRate < 1;
if (failed) {
  console.error(`\nFAIL: recall ${recall.toFixed(3)} (min 0.80), refusal ${pct(refusalRate)} (min 100%)`);
  process.exit(1);
}
console.log("PASS");
