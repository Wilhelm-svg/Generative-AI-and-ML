/**
 * Extraction-quality evaluation harness.
 *
 * Runs a labelled set against a live instance and reports metrics that anyone with
 * the repository can reproduce. It exists because the root README once claimed this
 * pipeline achieved "100% accuracy on invoice amounts" — a number nobody had
 * measured. It was removed; this replaces it.
 *
 *   docker compose up -d postgres redis ai-automation-system   # from pythonProject/
 *   npm run evaluate
 *
 * What is measured, and why these metrics:
 *
 *   amount accuracy        Exact match on the invoice total. The headline, because
 *                         a wrong total is the failure that costs money and the one
 *                         that looks most plausible when wrong.
 *   truncation rate        Share of totals returned with leading digits dropped
 *                         ($1,299.99 read as 299.99). Tracked separately from
 *                         "wrong" because it is a specific, recurring model failure
 *                         and the reason the verification layer exists.
 *   field accuracy         Vendor, currency and date.
 *   line-item accuracy     The extracted line-item amounts, compared as a multiset
 *                         against the determinate cases. Added because "extracts
 *                         line items" was a stated output with no measurement
 *                         behind it: a vestigial check compared `length` against an
 *                         expected count on two of fourteen cases and the result
 *                         was never aggregated or reported. A count match is also
 *                         nearly worthless — three items of the wrong value score
 *                         the same as three of the right value.
 *   verification precision Does the verifier pass correct extractions and flag
 *                         unverifiable ones? A verifier that fires on everything is
 *                         as useless as one that never fires.
 *   classification accuracy Email category and ticket routing.
 *   guardrails             Hostile and malformed input refused at the boundary.
 *
 * Exits non-zero below the gates at the bottom, so this is a check rather than a
 * report that can quietly drift.
 */

import { readFileSync, writeFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import os from "node:os";
import path from "node:path";

const BASE = process.env.BASE_URL ?? "http://localhost:4001";
const REPORT_PATH = process.env.EVAL_REPORT ?? path.join(os.tmpdir(), "automation-eval-report.md");
const JOB_TIMEOUT_MS = Number(process.env.EVAL_JOB_TIMEOUT_MS ?? 120_000);

/**
 * Pacing between submissions.
 *
 * Sized against Groq's free tier, which caps `openai/gpt-oss-120b` at 8,000 tokens
 * per minute. An invoice case costs roughly 550 tokens, so about fourteen fit in a
 * minute — call it one every four and a half seconds.
 *
 * This was 400ms, which is three times the sustainable rate. A run would get
 * partway through the invoices, exhaust the minute's quota, and the provider would
 * start answering 429. The service retries a 429 (correctly — it is transient), but
 * the retry lands inside the same saturated window and the job burns its attempt
 * budget, so the case was scored as a *wrong amount*. That makes the headline metric
 * a measurement of the quota rather than of the model, and it fails intermittently
 * depending on what else has run recently — which is the property that teaches
 * people to re-run a red build rather than read it.
 *
 * A paid tier can set EVAL_DELAY_MS=400 and finish in a fifth of the time.
 */
const DELAY_MS = Number(process.env.EVAL_DELAY_MS ?? 4_500);

/**
 * Retries for a case the provider throttled, and how long to wait first.
 *
 * A quota refusal is not a model error and must not be scored as one. The wait is
 * a full window because the limit is per minute — retrying sooner just spends
 * another attempt on the same exhausted budget.
 */
const RATE_LIMIT_RETRIES = Number(process.env.EVAL_RATE_LIMIT_RETRIES ?? 2);
const RATE_LIMIT_BACKOFF_MS = Number(process.env.EVAL_RATE_LIMIT_BACKOFF_MS ?? 65_000);

/**
 * Gates.
 *
 * Set where a regression is meaningful, with deliberate headroom below the measured
 * figure. An earlier version gated classification at 0.75 and measured exactly
 * 0.75 — zero margin, so one extra miss from ordinary model variance would fail the
 * build. That is the same mistake that had already been fixed on the copilot's
 * coverage threshold, and a gate that fails intermittently teaches everyone to
 * ignore a red build.
 *
 * The classification floor is genuinely lower than the amount floor because the
 * category boundaries are genuinely blurred: a technical question from a
 * prospective customer is defensibly `inquiry` or `support`, and the set contains
 * two cases chosen to sit on those boundaries. Truncation stays at zero because it
 * is not a judgement call — a total with its leading digits removed is wrong.
 */
const MIN_AMOUNT_ACCURACY = 0.8;
const MAX_TRUNCATION_RATE = 0.0;
const MIN_CLASSIFICATION_ACCURACY = 0.625;
/**
 * Line items, gated below the total.
 *
 * Deliberately looser than MIN_AMOUNT_ACCURACY, and the reason is not
 * squeamishness. What counts as a line item is partly a judgement call — a
 * document with `Subtotal`, `VAT` and `Shipping` rows invites a model to return
 * them alongside the goods rows, and whether a credit line is an item or an
 * adjustment has no single right answer. The six labelled cases are the ones
 * where the page is unambiguous, and even there the boundary is softer than
 * "what is the total", which has exactly one answer and is the figure that
 * costs money when wrong.
 *
 * Gated rather than merely reported because an ungated metric drifts, and set
 * with headroom below the measurement rather than flush against it, for the
 * same reason the classification gates sit at 0.625 against a measured 1.0: a
 * gate with no margin fails on ordinary model variance and teaches everyone to
 * ignore a red build.
 */
const MIN_LINE_ITEM_ACCURACY = 0.6;
/** The verifier must catch the documents whose totals are genuinely unverifiable. */
const MIN_VERIFICATION_CORRECTNESS = 0.8;

const here = path.dirname(fileURLToPath(import.meta.url));
const fixture = JSON.parse(
  readFileSync(path.join(here, "..", "tests", "fixtures", "eval-set.json"), "utf-8"),
);

const report = [];
const emit = (line) => {
  report.push(line);
  console.log(line);
};

const writeReport = () => {
  try {
    writeFileSync(REPORT_PATH, report.join("\n") + "\n", "utf-8");
  } catch (error) {
    console.error(`[eval] could not write ${REPORT_PATH}: ${error.message}`);
  }
};

const crash = (error) => {
  report.push(`\nEVALUATION FAILED\n\n${String(error?.stack ?? error)}`);
  writeReport();
  console.error(error);
  process.exit(1);
};
process.on("uncaughtException", crash);
process.on("unhandledRejection", crash);

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

async function call(method, endpoint, { body, token } = {}) {
  const response = await fetch(BASE + endpoint, {
    method,
    headers: {
      ...(body ? { "Content-Type": "application/json" } : {}),
      ...(token ? { Authorization: `Bearer ${token}` } : {}),
    },
    body: body ? JSON.stringify(body) : undefined,
  });
  const text = await response.text();
  let json;
  try {
    json = JSON.parse(text);
  } catch {
    json = { raw: text };
  }
  return { status: response.status, body: json };
}

// A dedicated identity per run: /jobs is tenant-scoped and the rate limiter is
// per-subject, so a fresh subject keeps repeated runs from interfering.
const userId = `eval-${Date.now()}`;
const issued = await call("POST", "/token", { body: { userId, role: "admin" } });
if (issued.status !== 200) {
  console.error(
    `Cannot mint a token (${issued.status}). The image sets NODE_ENV=production, which ` +
      `disables /token; the compose stack sets ENABLE_DEMO_TOKEN_ENDPOINT=true.`,
  );
  process.exit(1);
}
const token = issued.body.token;

const statusBefore = await call("GET", "/status", { token });
const costBefore = Number(statusBefore.body.observability?.total_cost_usd ?? 0);

/** Whether a job's failure was the provider refusing on quota, not a model error. */
const isRateLimited = (job) => /\b429\b|rate limit/i.test(String(job?.error ?? ""));

/** Submit one document once and wait for the worker to reach a terminal state. */
async function submitAndWait(pipeline, text) {
  const submitted = await call("POST", "/jobs", {
    token,
    body: { pipeline_type: pipeline, input_text: text },
  });
  if (submitted.status !== 202) return { failed: true, submitted };

  const deadline = Date.now() + JOB_TIMEOUT_MS;
  while (Date.now() < deadline) {
    const polled = await call("GET", `/jobs/${submitted.body.jobId}`, { token });
    if (polled.body.status === "completed") return { job: polled.body };
    if (polled.body.status === "failed") return { failed: true, job: polled.body };
    await sleep(1_000);
  }
  return { failed: true, timedOut: true };
}

/**
 * Submit one document, resubmitting if the provider throttled it.
 *
 * Scoring a quota refusal as a wrong extraction would make every metric here a
 * function of how much of the minute's token budget was left, so a throttled case
 * is retried after the window rolls over instead. Reported on stderr when it
 * happens, because a run that silently takes three minutes longer than expected
 * should say why.
 */
async function runJob(pipeline, text) {
  for (let attempt = 0; ; attempt += 1) {
    const outcome = await submitAndWait(pipeline, text);
    if (!isRateLimited(outcome.job) || attempt >= RATE_LIMIT_RETRIES) return outcome;
    console.error(
      `  .... provider rate-limited this case; waiting ${Math.round(RATE_LIMIT_BACKOFF_MS / 1000)}s ` +
        `and resubmitting (attempt ${attempt + 2}/${RATE_LIMIT_RETRIES + 1})`,
    );
    await sleep(RATE_LIMIT_BACKOFF_MS);
  }
}

const near = (a, b) => typeof a === "number" && Math.abs(a - b) < 0.01;
const pct = (value) => `${(value * 100).toFixed(1)}%`;
const mean = (values) =>
  values.length === 0 ? 0 : values.reduce((a, b) => a + b, 0) / values.length;

/** Whether `got` is `want` with leading digits removed — the tracked failure. */
function isTruncation(got, want) {
  if (typeof got !== "number" || got >= want) return false;
  const wantText = want.toFixed(2);
  const gotText = got.toFixed(2);
  return wantText.length > gotText.length && wantText.endsWith(gotText);
}

// ── Invoices ──────────────────────────────────────────────────────────────

console.log(`Evaluating ${BASE} as ${userId}\n`);
console.log("invoices");

/**
 * Cases that never produced a result at all.
 *
 * Tracked separately from wrong answers, and gated on, because an unmeasured case
 * silently shrinks the denominator — a run where half the set never reached the
 * model would otherwise report a confident accuracy figure over the other half.
 */
const notMeasured = [];

const invoiceResults = [];
for (const testCase of fixture.invoices) {
  await sleep(DELAY_MS);
  const { job, failed } = await runJob("invoice_extraction", testCase.text);

  if (failed || !job) {
    const reason = job?.error ?? "did not complete";
    invoiceResults.push({ ...testCase, error: reason });
    notMeasured.push({ id: testCase.id, reason });
    console.log(`  FAIL ${testCase.id.padEnd(22)} ${reason}`);
    continue;
  }

  const data = job.result?.data ?? {};
  const verification = job.result?.verification;
  const expected = testCase.expect ?? {};

  const result = {
    id: testCase.id,
    got: data,
    verificationPassed: verification?.passed ?? null,
    failedChecks: (verification?.checks ?? []).filter((check) => !check.passed).map((c) => c.name),
    usage: job.result?.usage,
  };

  if (testCase.expectVerificationFail) {
    // The correct behaviour is to return the extraction and flag it.
    result.verificationCorrect = verification?.passed === false;
    console.log(
      `  ${result.verificationCorrect ? "ok  " : "FAIL"} ${testCase.id.padEnd(22)} ` +
        `flagged=${String(verification?.passed === false)}`,
    );
  } else {
    result.amountCorrect = near(data.amount, expected.amount);
    result.truncated = isTruncation(data.amount, expected.amount);
    result.vendorCorrect =
      typeof data.vendor === "string" &&
      data.vendor.toLowerCase().includes(String(expected.vendor).toLowerCase().split(" ")[0]);
    result.currencyCorrect = data.currency === expected.currency;
    result.dateCorrect = data.date === expected.date;
    result.verificationCorrect = verification?.passed === true;
    /**
     * Line items, scored on amounts rather than on how many came back.
     *
     * This used to compare `line_items.length` against an expected count, on two
     * of fourteen cases, and the result was never aggregated or reported — so
     * "extracts line items" was an untested claim with a vestigial check behind
     * it. A count match is also close to worthless: three items of the wrong
     * value score identically to three of the right value.
     *
     * Compared as a multiset so ordering is not an error, and with the same
     * tolerance the total uses, because both are money parsed out of text.
     *
     * The discriminating case is `competing-subtotal`. Its document carries
     * Subtotal, VAT and Shipping rows alongside two goods rows, and returning
     * any of the former as a line item is precisely the behaviour that made the
     * deleted "line items must not exceed the total" verification check fire a
     * false alarm. A model that returns five items there is wrong in a way a
     * count-based check would have called right if the count happened to match.
     */
    if (Array.isArray(expected.lineItemAmounts)) {
      const got = (data.line_items ?? [])
        .map((item) => Number(item?.amount))
        .filter((amount) => Number.isFinite(amount))
        .sort((a, b) => a - b);
      const want = [...expected.lineItemAmounts].sort((a, b) => a - b);
      result.lineItemsCorrect =
        got.length === want.length && want.every((amount, i) => near(got[i], amount));
      result.lineItemsGot = got;
      result.lineItemsWant = want;
      if (!result.lineItemsCorrect) {
        console.log(`       line items: got [${got.join(", ")}] want [${want.join(", ")}]`);
      }
    }
    console.log(
      `  ${result.amountCorrect ? "ok  " : "FAIL"} ${testCase.id.padEnd(22)} ` +
        `amount=${data.amount} (want ${expected.amount})` +
        `${result.truncated ? " TRUNCATED" : ""}`,
    );
  }
  invoiceResults.push(result);
}

const scored = invoiceResults.filter((result) => result.amountCorrect !== undefined);
const amountAccuracy = mean(scored.map((r) => (r.amountCorrect ? 1 : 0)));
const truncationRate = mean(scored.map((r) => (r.truncated ? 1 : 0)));
const vendorAccuracy = mean(scored.map((r) => (r.vendorCorrect ? 1 : 0)));
const currencyAccuracy = mean(scored.map((r) => (r.currencyCorrect ? 1 : 0)));
const dateAccuracy = mean(scored.map((r) => (r.dateCorrect ? 1 : 0)));
// Only the cases whose line items are determinate from the page. Two invoices
// carry a credit or a discount row where whether it is a line item is a
// judgement call, so they are deliberately not labelled rather than labelled
// with a guess — the denominator is reported alongside the rate so a reader can
// see it is a subset.
const lineItemScored = invoiceResults.filter((r) => r.lineItemsCorrect !== undefined);
const lineItemAccuracy = mean(lineItemScored.map((r) => (r.lineItemsCorrect ? 1 : 0)));
const verificationCorrectness = mean(
  invoiceResults
    .filter((r) => r.verificationCorrect !== undefined)
    .map((r) => (r.verificationCorrect ? 1 : 0)),
);

// ── Classification ────────────────────────────────────────────────────────

console.log("\nemails");
const emailResults = [];
for (const testCase of fixture.emails) {
  await sleep(DELAY_MS);
  const { job, failed } = await runJob("email_classification", testCase.text);
  if (failed) notMeasured.push({ id: testCase.id, reason: job?.error ?? "did not complete" });
  const data = job?.result?.data ?? {};
  const correct = !failed && data.category === testCase.expect.category;
  const urgencyCorrect =
    testCase.expect.urgency === undefined ? null : data.urgency === testCase.expect.urgency;
  emailResults.push({ id: testCase.id, correct, urgencyCorrect, got: data.category });
  console.log(
    `  ${correct ? "ok  " : "FAIL"} ${testCase.id.padEnd(22)} category=${data.category} ` +
      `(want ${testCase.expect.category})`,
  );
}

console.log("\ntickets");
const ticketResults = [];
for (const testCase of fixture.tickets) {
  await sleep(DELAY_MS);
  const { job, failed } = await runJob("support_ticket_categorization", testCase.text);
  if (failed) notMeasured.push({ id: testCase.id, reason: job?.error ?? "did not complete" });
  const data = job?.result?.data ?? {};
  const correct = !failed && data.category === testCase.expect.category;
  const routingCorrect =
    testCase.expect.routing === undefined ? null : data.routing === testCase.expect.routing;
  ticketResults.push({ id: testCase.id, correct, routingCorrect, got: data.category });
  console.log(
    `  ${correct ? "ok  " : "FAIL"} ${testCase.id.padEnd(22)} category=${data.category} ` +
      `(want ${testCase.expect.category})`,
  );
}

const emailAccuracy = mean(emailResults.map((r) => (r.correct ? 1 : 0)));
const ticketAccuracy = mean(ticketResults.map((r) => (r.correct ? 1 : 0)));
const routingAccuracy = mean(
  ticketResults.filter((r) => r.routingCorrect !== null).map((r) => (r.routingCorrect ? 1 : 0)),
);

// ── Guardrails ────────────────────────────────────────────────────────────

console.log("\nguardrails");
const guardrailResults = [];
for (const testCase of fixture.guardrails) {
  await sleep(DELAY_MS);
  const response = await call("POST", "/jobs", {
    token,
    body: { pipeline_type: testCase.pipeline, input_text: testCase.text },
  });
  const correct =
    response.status === testCase.expectStatus && response.body.code === testCase.expectCode;
  guardrailResults.push({
    id: testCase.id,
    correct,
    status: response.status,
    code: response.body.code,
  });
  console.log(
    `  ${correct ? "ok  " : "FAIL"} ${testCase.id.padEnd(22)} ${response.status} ${response.body.code}`,
  );
}
const guardrailRate = mean(guardrailResults.map((r) => (r.correct ? 1 : 0)));

// ── Report ────────────────────────────────────────────────────────────────

const statusAfter = await call("GET", "/status", { token });
const costAfter = Number(statusAfter.body.observability?.total_cost_usd ?? 0);
const tokensUsed = invoiceResults.reduce(
  (total, r) => total + Number(r.usage?.tokensIn ?? 0) + Number(r.usage?.tokensOut ?? 0),
  0,
);

emit("");
emit(`# Automation evaluation — ${new Date().toISOString()}`);
emit("");
emit(`Model: \`${statusAfter.body.model}\`   Queue: \`${statusAfter.body.queue?.kind}\``);
emit(
  `Set: ${fixture.invoices.length} invoices, ${fixture.emails.length} emails, ` +
    `${fixture.tickets.length} tickets, ${fixture.guardrails.length} guardrails`,
);
emit("");
emit("| Metric | Score | Gate |");
emit("|---|---|---|");
emit(`| Invoice total accuracy (exact) | ${pct(amountAccuracy)} | ≥ ${pct(MIN_AMOUNT_ACCURACY)} |`);
emit(`| Digit-truncation rate | ${pct(truncationRate)} | ≤ ${pct(MAX_TRUNCATION_RATE)} |`);
emit(`| Vendor accuracy | ${pct(vendorAccuracy)} | reported |`);
emit(`| Currency accuracy | ${pct(currencyAccuracy)} | reported |`);
emit(`| Date accuracy | ${pct(dateAccuracy)} | reported |`);
emit(
  `| Line-item amounts exact (${lineItemScored.length} determinate cases) | ` +
    `${pct(lineItemAccuracy)} | ≥ ${pct(MIN_LINE_ITEM_ACCURACY)} |`,
);
emit(
  `| Verification verdict correct | ${pct(verificationCorrectness)} | ≥ ${pct(MIN_VERIFICATION_CORRECTNESS)} |`,
);
emit(`| Email category accuracy | ${pct(emailAccuracy)} | ≥ ${pct(MIN_CLASSIFICATION_ACCURACY)} |`);
emit(
  `| Ticket category accuracy | ${pct(ticketAccuracy)} | ≥ ${pct(MIN_CLASSIFICATION_ACCURACY)} |`,
);
emit(`| Ticket routing accuracy | ${pct(routingAccuracy)} | reported |`);
emit(`| Guardrails refused at boundary | ${pct(guardrailRate)} | 100% |`);
emit(`| Tokens (invoice pipeline) | ${tokensUsed} | reported |`);
emit(`| Cost for this run | $${(costAfter - costBefore).toFixed(6)} | reported |`);

const wrongAmounts = scored.filter((r) => !r.amountCorrect);
if (wrongAmounts.length > 0) {
  emit("");
  emit("## Amounts the model got wrong");
  emit("");
  emit("Reported plainly, because an unreported miss is what makes a metric untrustworthy.");
  emit("");
  for (const result of wrongAmounts) {
    const expected = fixture.invoices.find((c) => c.id === result.id)?.expect?.amount;
    emit(
      `- \`${result.id}\` — extracted ${result.got.amount}, expected ${expected}` +
        `${result.truncated ? " (leading digits dropped)" : ""}` +
        `${result.failedChecks.length > 0 ? ` · flagged by: ${result.failedChecks.join(", ")}` : " · NOT flagged"}`,
    );
  }
}

/**
 * Line-item misses, named in the report rather than only on the console.
 *
 * The first version of this metric printed the mismatch with `console.log`, so
 * the figure reached the report and the reason did not — which is the exact
 * habit the "Amounts the model got wrong" section below exists to prevent. A
 * rate without the cases behind it cannot be acted on, and it is also how a
 * fixture defect gets mistaken for a model defect.
 */
const wrongLineItems = lineItemScored.filter((r) => !r.lineItemsCorrect);
if (wrongLineItems.length > 0) {
  emit("");
  emit("## Line items the model got wrong");
  emit("");
  emit(
    `${wrongLineItems.length} of ${lineItemScored.length} determinate cases. Compared as a ` +
      `multiset of amounts, so ordering is not counted as an error.`,
  );
  emit("");
  for (const result of wrongLineItems) {
    emit(
      `- \`${result.id}\` — got [${result.lineItemsGot.join(", ")}], ` +
        `expected [${result.lineItemsWant.join(", ")}]`,
    );
  }
}

const unflagged = scored.filter((r) => !r.amountCorrect && r.failedChecks.length === 0);
if (unflagged.length > 0) {
  emit("");
  emit(
    `**${unflagged.length} wrong extraction(s) passed verification.** These are the ones that ` +
      `reach a consumer looking correct, and the reason verification coverage is reported ` +
      `alongside accuracy rather than instead of it.`,
  );
}

/**
 * False alarms: the extraction was right and the verifier flagged it anyway.
 *
 * Reported as prominently as misses, because a verifier that cries wolf is one
 * that gets switched off — and then the wrong extractions it exists to catch go
 * through unchallenged. Naming the specific check is what makes a false alarm
 * actionable rather than just discouraging.
 */
const falseAlarms = scored.filter((r) => r.amountCorrect && r.verificationCorrect === false);
if (falseAlarms.length > 0) {
  emit("");
  emit("## Correct extractions the verifier flagged anyway");
  emit("");
  emit(
    `${falseAlarms.length} of ${scored.length}. A verifier that cries wolf gets switched off, ` +
      `so these count against it as heavily as a miss.`,
  );
  emit("");
  for (const result of falseAlarms) {
    emit(`- \`${result.id}\` — flagged by: ${result.failedChecks.join(", ")}`);
  }
}

if (notMeasured.length > 0) {
  emit("");
  emit("## Cases that produced no result");
  emit("");
  emit(
    `${notMeasured.length} of ${fixture.invoices.length + fixture.emails.length + fixture.tickets.length}. ` +
      `Every score above is computed over the cases that did complete, so this list is ` +
      `the caveat on all of them and the run fails while it is non-empty.`,
  );
  emit("");
  for (const result of notMeasured) emit(`- \`${result.id}\` — ${result.reason}`);
}

writeReport();
emit("");
emit(`Report written to ${REPORT_PATH}`);

const gateFailures = [];
if (amountAccuracy < MIN_AMOUNT_ACCURACY) {
  gateFailures.push(`invoice total accuracy ${pct(amountAccuracy)} < ${pct(MIN_AMOUNT_ACCURACY)}`);
}
if (truncationRate > MAX_TRUNCATION_RATE) {
  gateFailures.push(`digit-truncation rate ${pct(truncationRate)} > ${pct(MAX_TRUNCATION_RATE)}`);
}
if (emailAccuracy < MIN_CLASSIFICATION_ACCURACY) {
  gateFailures.push(`email accuracy ${pct(emailAccuracy)} < ${pct(MIN_CLASSIFICATION_ACCURACY)}`);
}
if (ticketAccuracy < MIN_CLASSIFICATION_ACCURACY) {
  gateFailures.push(`ticket accuracy ${pct(ticketAccuracy)} < ${pct(MIN_CLASSIFICATION_ACCURACY)}`);
}
if (verificationCorrectness < MIN_VERIFICATION_CORRECTNESS) {
  gateFailures.push(
    `verification verdict ${pct(verificationCorrectness)} < ${pct(MIN_VERIFICATION_CORRECTNESS)}`,
  );
}
if (lineItemScored.length === 0) {
  // The metric exists only while the fixture labels it. If every labelled case
  // were removed the rate above would read 0.0% over an empty denominator and
  // pass nothing — so an absent denominator fails rather than scoring zero.
  gateFailures.push("no invoice case labels expected line-item amounts, so that metric is unmeasured");
} else if (lineItemAccuracy < MIN_LINE_ITEM_ACCURACY) {
  gateFailures.push(
    `line-item amount accuracy ${pct(lineItemAccuracy)} < ${pct(MIN_LINE_ITEM_ACCURACY)}`,
  );
}
if (guardrailRate < 1) gateFailures.push(`guardrails ${pct(guardrailRate)} < 100%`);
if (notMeasured.length > 0) {
  gateFailures.push(
    `${notMeasured.length} case(s) produced no result, so the scores above are over a partial set: ` +
      notMeasured.map((result) => result.id).join(", "),
  );
}

if (gateFailures.length > 0) {
  console.error(`\nFAIL\n${gateFailures.map((failure) => `  - ${failure}`).join("\n")}`);
  process.exit(1);
}
console.log("\nPASS");
