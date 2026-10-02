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
import os from "node:os";
import path from "node:path";

const BASE = process.env.BASE_URL ?? "http://localhost:4002";

/**
 * `os.tmpdir()`, not a hardcoded `/tmp`.
 *
 * A literal "/tmp/eval-report.md" resolves to `C:\tmp\` on Windows, which does
 * not exist — so the harness printed a full set of metrics and then died with
 * ENOENT and a non-zero exit. It looked like an evaluation failure on a run that
 * had actually passed.
 */
const REPORT_PATH = process.env.EVAL_REPORT ?? path.join(os.tmpdir(), "copilot-eval-report.md");

const TOP_K = 5;

/**
 * Gates.
 *
 * These were two inline magic numbers in the final `if` — `recall < 0.8 ||
 * refusalRate < 1`. Named here with their reasoning, and extended, because
 * three of the six published metrics were reported without any floor at all:
 * precision, groundedness and the hallucination rate could each halve and the
 * run would still exit 0.
 *
 * Refusal is gated hardest, at 100%. Unlike the retrieval and judge scores it
 * is not a judgement call — the corpus either contains a supporting document or
 * it does not — and a RAG service that answers an unanswerable question is
 * doing the one thing this architecture exists to prevent.
 *
 * The judge floors sit well below the measured figures on purpose. An LLM judge
 * is itself non-deterministic, so a gate flush against the last measurement
 * fails on the judge's variance rather than on the service's behaviour, and a
 * gate that fails intermittently teaches everyone to re-run a red build instead
 * of reading it. That lesson is recorded in the planning agent's harness, whose
 * classification gate was once set to exactly its measured score.
 */
const MIN_RECALL = 0.8;
const MIN_PRECISION = 0.7;
const MIN_REFUSAL_RATE = 1.0;
const MIN_GROUNDEDNESS = 0.6;
const MAX_HALLUCINATION_PCT = 5.0;

/**
 * Whether the retrieval figures from this run describe semantic search.
 *
 * `src/embeddings.ts` degrades to a hash-based vector when no embeddings
 * provider is configured, and a hash places strings near each other when they
 * share characters — so it scores "Python" against "Pythagoras" highly and
 * against "Guido van Rossum" at chance. The labelled queries here are
 * deliberately paraphrased so they do not share wording with the source
 * passage, which is exactly the case a lexical embedder cannot serve.
 *
 * Read from `/status`, which publishes `embeddingSemantic` because the Embedder
 * interface now declares it. The first version of this check regex-matched the
 * provider *name* for "lexical", which made the correctness of a published
 * metric depend on a string that exists for logging — a new provider named
 * something innocuous would have been scored and gated as semantic without
 * anyone choosing that.
 *
 * Defaults to **false** when the field is absent. An older container that does
 * not report it gets the conservative regime: retrieval reported, not gated.
 * The alternative default would silently enforce semantic floors against an
 * unknown embedder.
 */
const isSemantic = (status) => status?.embeddingSemantic === true;

/**
 * Always leave a readable artefact, including on failure: a harness that dies
 * silently is worse than no harness.
 *
 * The write is itself guarded. An unwritable report path is a reason to print
 * the error, never a reason to throw a second one from inside the handler that
 * exists to report the first.
 */
const writeReport = (contents) => {
  try {
    writeFileSync(REPORT_PATH, contents, "utf-8");
    return true;
  } catch (error) {
    console.error(`[eval] could not write ${REPORT_PATH}: ${error.message}`);
    return false;
  }
};

const crash = (error) => {
  writeReport(`EVALUATION FAILED\n\n${String(error?.stack ?? error)}\n`);
  console.error(error);
  process.exit(1);
};
process.on("uncaughtException", crash);
process.on("unhandledRejection", crash);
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

/**
 * Baseline spend and index size, read before anything is ingested.
 *
 * `/status` reports the project's all-time totals, so quoting them directly makes
 * "cost for the run" grow every time the harness is run against the same
 * database — it was reported as $0.0101, then $0.0137, then $0.0173 for three
 * identical runs. The run's own cost is the delta.
 */
const baseline = await request("GET", "/status", undefined, token);
const costBefore = Number(baseline.observability?.total_cost_usd ?? 0);
const chunksBefore = Number(baseline.corpus?.chunks ?? 0);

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
const semantic = isSemantic(status);

emit(`Model: \`${status.model}\`   Embeddings: \`${status.embeddingProvider}\` (${status.embeddingDimensions}d)`);
emit(
  `Corpus: ${fixture.documents.length} documents ingested this run ` +
    `(${Number(status.corpus.chunks) - chunksBefore} chunks), ` +
    `${status.corpus.chunks} chunks in the index`,
);
emit(`Queries: ${answerable.length} answerable, ${unanswerable.length} unanswerable`);
emit("");

if (!semantic) {
  emit(
    `> **Retrieval below is NOT semantic search.** The embedder is ` +
      `\`${status.embeddingProvider}\`, the hash-based fallback used when no ` +
      `provider is configured. It matches on shared characters, and the labelled ` +
      `queries here are deliberately paraphrased so they do not share wording with ` +
      `the source passage — so precision and recall from this run are a floor, not ` +
      `a measurement of this architecture, and they are **not comparable** to any ` +
      `figure measured with a real provider. Set \`EMBEDDINGS_BASE_URL\` to any ` +
      `OpenAI-compatible 768-dimension endpoint to measure the real thing. The ` +
      `retrieval gates are reported rather than enforced in this regime; refusal ` +
      `and the judge scores are enforced either way.`,
  );
  emit("");
}

if (Number(status.corpus.documents) > fixture.documents.length * 2) {
  emit(
    `> **The index holds ${status.corpus.documents} documents and this run ingested ` +
      `${fixture.documents.length}.** The rest are from earlier runs: there is no ` +
      `content-hash idempotency key, so re-ingesting the same file adds its chunks ` +
      `again. Those extra documents are live distractors competing for every ` +
      `citation slot, which depresses precision against a figure measured on a ` +
      `clean index. Reset with \`docker compose down -v\` before a run whose ` +
      `retrieval numbers are going to be published.`,
  );
  emit("");
}
emit("| Metric | Score |");
emit("|---|---|");
emit(`| Precision@${TOP_K} | ${precision.toFixed(3)} |`);
emit(`| Recall@${TOP_K} | ${recall.toFixed(3)} |`);
emit(`| Correct refusal rate | ${pct(refusalRate)} (${unanswerable.filter((r) => r.declined).length}/${unanswerable.length}) |`);
emit(`| Groundedness (LLM judge) | ${evaluation.evaluation.avg_groundedness ?? "n/a"} |`);
emit(`| Answer relevance (LLM judge) | ${evaluation.evaluation.avg_answer_relevance ?? "n/a"} |`);
emit(`| Hallucination rate | ${evaluation.evaluation.hallucination_rate_pct ?? "n/a"}% |`);
emit(`| p95 latency (service, all time) | ${status.observability.p95_latency_ms} ms |`);
emit(
  `| Cost for this run | $${(Number(status.observability.total_cost_usd) - costBefore).toFixed(6)} |`,
);
emit(`| Cost for the project, all time | $${status.observability.total_cost_usd} |`);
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

if (writeReport(report.join("\n") + "\n")) console.log(`Report written to ${REPORT_PATH}`);

// Non-zero exit on a clear quality regression makes this usable as a gate.
const groundedness = Number(evaluation.evaluation.avg_groundedness ?? NaN);
const hallucinationPct = Number(evaluation.evaluation.hallucination_rate_pct ?? NaN);

const gateFailures = [];

// Retrieval is enforced only when the embedder can actually do semantic search.
// See `isSemantic`: applying the same floor to the hash fallback would fail for
// an environmental reason and read as a retrieval regression.
if (semantic) {
  if (recall < MIN_RECALL) {
    gateFailures.push(`recall@${TOP_K} ${recall.toFixed(3)} < ${MIN_RECALL.toFixed(2)}`);
  }
  if (precision < MIN_PRECISION) {
    gateFailures.push(`precision@${TOP_K} ${precision.toFixed(3)} < ${MIN_PRECISION.toFixed(2)}`);
  }
} else {
  console.log(
    `  [eval] retrieval gates not enforced: embedder is '${status.embeddingProvider}', ` +
      `not a semantic provider. recall=${recall.toFixed(3)} precision=${precision.toFixed(3)} reported only.`,
  );
}

// Enforced in both regimes. Refusal depends on the relevance ceiling rather than
// on embedding quality, and the judge reads the answer against whatever context
// was actually supplied — so a weak retriever shows up as a weak answer, not as
// a licence to invent one.
if (refusalRate < MIN_REFUSAL_RATE) {
  gateFailures.push(`correct refusal rate ${pct(refusalRate)} < ${pct(MIN_REFUSAL_RATE)}`);
}

// NaN is not a pass. An absent judge score means the background evaluation did
// not run, which is a broken measurement rather than a good one — and `NaN <
// 0.6` is false, so a bare comparison would have let it through.
if (!Number.isFinite(groundedness)) {
  gateFailures.push("groundedness is unavailable, so answer quality was not measured this run");
} else if (groundedness < MIN_GROUNDEDNESS) {
  gateFailures.push(`groundedness ${groundedness.toFixed(3)} < ${MIN_GROUNDEDNESS.toFixed(2)}`);
}

if (!Number.isFinite(hallucinationPct)) {
  gateFailures.push("hallucination rate is unavailable, so it was not measured this run");
} else if (hallucinationPct > MAX_HALLUCINATION_PCT) {
  gateFailures.push(
    `hallucination rate ${hallucinationPct.toFixed(1)}% > ${MAX_HALLUCINATION_PCT.toFixed(1)}%`,
  );
}

if (gateFailures.length > 0) {
  console.error(`\nFAIL\n${gateFailures.map((line) => `  - ${line}`).join("\n")}`);
  process.exit(1);
}
console.log("PASS");
