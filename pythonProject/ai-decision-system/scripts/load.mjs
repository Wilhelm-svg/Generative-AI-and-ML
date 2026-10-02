#!/usr/bin/env node
/**
 * Concurrency limit for POST /predict, measured rather than asserted.
 *
 * Why this service and not a busier one
 * ─────────────────────────────────────
 * Nothing on this platform published a single concurrency figure. The only
 * throughput number anywhere was this service's 2.3 µs per scoring call, which
 * is the dot product in isolation and says nothing about what happens when
 * fifty callers arrive at once.
 *
 * This is the right service to answer that, and the reason is that it has **no
 * provider**. The other four spend most of their wall time inside a hosted
 * model, so loading them measures Groq's queue and the free tier's token
 * budget — which is a measurement of somebody else's capacity, moves between
 * runs, and costs money to take. Here the model is 55 weights compiled into the
 * process. Whatever bends under load is this service's own: the event loop, the
 * JSON parsing, the validator, the Postgres pool, the Redis rate limiter.
 *
 * What it reports
 * ───────────────
 * For each concurrency level: throughput, p50/p95/p99, error rate, and the
 * breakdown of non-2xx responses by status. The last of those is the point —
 * a "failure" at high concurrency is usually the rate limiter working correctly
 * (429) or the pool refusing to grow (503), and calling either an error would
 * misreport a system behaving as designed.
 *
 * It prints a limit and does not gate on one. A throughput threshold is a
 * property of the machine it ran on, so turning this into a pass/fail check
 * would produce a gate that fails on a busy laptop and passes on an idle one.
 * The figure belongs in the README with the hardware named, which is what the
 * README does.
 *
 *   docker compose up -d postgres redis ai-decision-system   # from platform/
 *   node scripts/load.mjs
 *   LOAD_LEVELS=1,8,32 LOAD_REQUESTS=500 node scripts/load.mjs
 */

import { readFileSync, writeFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import os from "node:os";
import path from "node:path";

const BASE = process.env.BASE_URL ?? "http://localhost:4000";
const REPORT_PATH = process.env.LOAD_REPORT ?? path.join(os.tmpdir(), "decision-load-report.md");

/**
 * Concurrency levels to sweep.
 *
 * Starts at 1 deliberately: without a single-threaded baseline there is nothing
 * to compare the concurrent numbers against, and "p95 was 40ms" means nothing
 * unless you know it was 4ms unloaded.
 */
const LEVELS = (process.env.LOAD_LEVELS ?? "1,4,16,64,128")
  .split(",")
  .map((n) => Number(n.trim()))
  .filter((n) => Number.isFinite(n) && n > 0);

/** Requests per level. Enough that a p99 means something without taking all day. */
const REQUESTS = Number(process.env.LOAD_REQUESTS ?? 400);

/**
 * Requests per identity before minting a fresh one.
 *
 * This exists because the first version of this script did not have it, and the
 * result was a measurement of the wrong thing presented as the right thing.
 *
 * The sliding-window limiter allows 60 requests per minute **per subject**. With
 * one token for the whole run, the first ~60 calls were served and every one
 * after that was refused — so the script reported 2,028 req/s at concurrency 16
 * with `429×400` beside it. That number was real, and it was the rate at which
 * the service can *reject* a throttled request. Nothing about prediction
 * throughput. Published unqualified it would have been the most flattering and
 * least meaningful figure in the repository.
 *
 * It was caught because the report breaks non-2xx out by status code instead of
 * folding them into an error rate. Had it said "0.3% errors" the run would have
 * looked like a success.
 *
 * Rotating the identity keeps each subject inside its own window, so the
 * limiter stays fully enabled and the path under test is the real one: validate,
 * score, write to Postgres, respond. The limiter's own behaviour is measured
 * separately at the end, where it is the subject rather than an obstacle.
 */
const ROTATE_AFTER = Number(process.env.LOAD_ROTATE_AFTER ?? 45);

/**
 * Warm-up requests, excluded from every statistic.
 *
 * The first call through a Node service pays for JIT, the first Postgres
 * connection and the first Redis round trip. Including those in a p99 measures
 * process startup and reports it as latency.
 */
const WARMUP = Number(process.env.LOAD_WARMUP ?? 30);

const here = path.dirname(fileURLToPath(import.meta.url));

/**
 * A real holdout row, not a synthetic one.
 *
 * The validator rejects absent features and the engineered-feature step runs on
 * whatever arrives, so a hand-written minimal body would exercise a cheaper path
 * than production traffic and flatter the result.
 */
const fixture = JSON.parse(
  readFileSync(path.join(here, "..", "tests", "fixtures", "holdout.json"), "utf-8"),
);
const sample = fixture.cases[0];
if (!sample?.fields) {
  console.error("holdout.json has no cases; run make-fixture.ps1 first");
  process.exit(1);
}

const report = [];
const emit = (line) => {
  report.push(line);
  console.log(line);
};

/** Monotonic suffix, so two identities minted in the same millisecond still differ. */
let identitySeq = 0;

/**
 * Mint a bearer token for a fresh subject.
 *
 * `/token` is not itself rate limited — the limiter runs inside `/predict`'s
 * handler and keys on the authenticated `userId` — so rotating identities does
 * not trade one throttle for another. It does mean the subject id must be
 * unique per mint, hence the sequence rather than the clock alone.
 */
async function mintIdentity() {
  const userId = `load-${process.pid}-${Date.now()}-${(identitySeq += 1)}`;
  const response = await fetch(`${BASE}/token`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ userId, role: "admin" }),
  });
  if (!response.ok) {
    console.error(
      `Cannot mint a token (${response.status}). The image sets NODE_ENV=production, ` +
        `which disables /token; the compose stack sets ENABLE_DEMO_TOKEN_ENDPOINT=true.`,
    );
    process.exit(1);
  }
  return { userId, token: (await response.json()).token };
}

/**
 * One request, timed.
 *
 * Returns the status so non-2xx can be classified rather than merely counted,
 * and so the caller can tell a throttled request from a served one without
 * inspecting a body.
 */
async function predict(token) {
  const started = process.hrtime.bigint();
  try {
    const response = await fetch(`${BASE}/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json", Authorization: `Bearer ${token}` },
      body: JSON.stringify({ fields: sample.fields }),
    });
    // Body must be drained or the socket is not released back to the agent,
    // which caps concurrency at something unrelated to the service.
    await response.arrayBuffer();
    return { ms: Number(process.hrtime.bigint() - started) / 1e6, status: response.status };
  } catch (error) {
    return { ms: Number(process.hrtime.bigint() - started) / 1e6, status: 0, error: error.message };
  }
}

/**
 * Drive `concurrency` workers until `total` requests are done.
 *
 * A fixed pool rather than `Promise.all` over every request at once: firing 400
 * simultaneous fetches measures Node's socket pool and the OS, not the service,
 * and the number it produces does not correspond to any concurrency a caller
 * would actually apply.
 */
async function runLevel(concurrency, total) {
  const latencies = [];
  const statuses = new Map();
  let issued = 0;
  let mints = 0;

  // Each worker holds its own identity and re-mints after ROTATE_AFTER calls,
  // so no subject approaches its 60/min allowance. The mint happens outside the
  // timed region of the request it precedes — `predict` times only the
  // /predict round trip — so token issuance does not inflate the latency
  // distribution. It does consume wall clock, and therefore shows up as a small
  // tax on throughput; that is reported honestly rather than subtracted.
  const started = process.hrtime.bigint();
  await Promise.all(
    Array.from({ length: concurrency }, async () => {
      let identity = await mintIdentity();
      mints += 1;
      let sinceRotation = 0;
      while (issued < total) {
        issued += 1;
        if (sinceRotation >= ROTATE_AFTER) {
          identity = await mintIdentity();
          mints += 1;
          sinceRotation = 0;
        }
        sinceRotation += 1;
        const { ms, status } = await predict(identity.token);
        latencies.push(ms);
        statuses.set(status, (statuses.get(status) ?? 0) + 1);
      }
    }),
  );
  const elapsedMs = Number(process.hrtime.bigint() - started) / 1e6;

  latencies.sort((a, b) => a - b);
  const at = (q) => latencies[Math.min(latencies.length - 1, Math.floor(q * latencies.length))];

  return {
    concurrency,
    requests: latencies.length,
    elapsedMs,
    rps: (latencies.length / elapsedMs) * 1000,
    p50: at(0.5),
    p95: at(0.95),
    p99: at(0.99),
    statuses,
    mints,
    ok: (statuses.get(201) ?? 0) + (statuses.get(200) ?? 0),
  };
}

console.log(`Load test against ${BASE}`);
console.log(`levels=[${LEVELS.join(", ")}]  requests/level=${REQUESTS}  warmup=${WARMUP}\n`);

process.stdout.write("warming up... ");
await runLevel(4, WARMUP);
console.log("done\n");

const results = [];
for (const level of LEVELS) {
  process.stdout.write(`  concurrency ${String(level).padStart(4)} ... `);
  const result = await runLevel(level, REQUESTS);
  results.push(result);
  const nonOk = [...result.statuses.entries()]
    .filter(([status]) => status !== 201 && status !== 200)
    .map(([status, n]) => `${status}×${n}`)
    .join(" ");
  console.log(
    `${result.rps.toFixed(0).padStart(6)} req/s   ` +
      `p50 ${result.p50.toFixed(1)}ms  p95 ${result.p95.toFixed(1)}ms  p99 ${result.p99.toFixed(1)}ms` +
      `${nonOk ? `   [${nonOk}]` : ""}`,
  );
}

// ── The limiter, measured as a subject rather than worked around ────────────

/**
 * How many requests one subject gets before it is refused.
 *
 * The sweep above rotates identities so the limiter never fires; that makes the
 * throughput figure meaningful but leaves the limiter unmeasured, and the
 * limiter is the number an operator actually needs — it is the ceiling a single
 * API consumer hits, which arrives long before the concurrency ceiling does.
 *
 * So it gets its own probe: one identity, sequential requests, stop at the
 * first refusal. The allowance is read off the service rather than copied from
 * the constant in shared/security.ts, because the point of measuring is to
 * catch the case where the two disagree.
 */
const PROBE_CEILING = Number(process.env.LOAD_PROBE_CEILING ?? 90);

process.stdout.write("\n  limiter probe (one subject, sequential) ... ");
const probeIdentity = await mintIdentity();
let servedBeforeRefusal = 0;
let probeRefusalStatus = null;
for (let i = 0; i < PROBE_CEILING; i += 1) {
  const { status } = await predict(probeIdentity.token);
  if (status === 201 || status === 200) {
    servedBeforeRefusal += 1;
    continue;
  }
  probeRefusalStatus = status;
  break;
}
console.log(
  probeRefusalStatus === null
    ? `no refusal within ${PROBE_CEILING} requests`
    : `${servedBeforeRefusal} served, then ${probeRefusalStatus}`,
);

// ── Report ──────────────────────────────────────────────────────────────────

const cpus = os.cpus();
emit("");
emit(`# Decision system load test — ${new Date().toISOString()}`);
emit("");
emit(`Target: \`${BASE}\`  ·  ${REQUESTS} requests per level, ${WARMUP} warm-up discarded`);
emit(`Host: ${cpus.length}× ${cpus[0]?.model?.trim() ?? "unknown"}, ${(os.totalmem() / 1e9).toFixed(1)} GB`);
emit(
  `Each worker rotates its identity every ${ROTATE_AFTER} requests, so no subject reaches its ` +
    `per-minute allowance and the sweep measures prediction throughput rather than rejection ` +
    `throughput. The limiter is measured separately below.`,
);
emit("");
emit("## Concurrency sweep");
emit("");
emit("| Concurrency | req/s | p50 | p95 | p99 | 2xx | other |");
emit("|---|---|---|---|---|---|---|");
for (const r of results) {
  const other = [...r.statuses.entries()]
    .filter(([s]) => s !== 201 && s !== 200)
    .map(([s, n]) => `${s === 0 ? "conn" : s}×${n}`)
    .join(", ");
  emit(
    `| ${r.concurrency} | ${r.rps.toFixed(0)} | ${r.p50.toFixed(1)} ms | ${r.p95.toFixed(1)} ms | ` +
      `${r.p99.toFixed(1)} ms | ${r.ok} | ${other || "—"} |`,
  );
}
emit("");

const baseline = results[0];
const peak = results.reduce((a, b) => (b.rps > a.rps ? b : a), results[0]);
const knee = results.find((r) => r.p95 > baseline.p95 * 4);

emit(`**Peak throughput ${peak.rps.toFixed(0)} req/s at concurrency ${peak.concurrency}.** ` +
  `Single-request baseline p95 is ${baseline.p95.toFixed(1)} ms.`);
emit("");

// The single-caller row routinely comes out slower per request than the first
// concurrent row. Left as measured and flagged, because quietly dropping the
// baseline would remove the only row the other rows can be read against.
if (results.length > 1 && results[1].p50 < baseline.p50) {
  emit(
    `Note the single-caller p50 (${baseline.p50.toFixed(1)} ms) is *higher* than the ` +
      `concurrency-${results[1].concurrency} p50 (${results[1].p50.toFixed(1)} ms). The service ` +
      `is not getting faster under load; at concurrency 1 it is idle between requests. CPU ` +
      `frequency scaling and a cold connection pool both produce this, and this harness does ` +
      `not separate them, so the figure is reported as measured rather than smoothed.`,
  );
  emit("");
}
if (knee) {
  emit(
    `**p95 crosses four times the unloaded baseline at concurrency ${knee.concurrency}**, ` +
      `reaching ${knee.p95.toFixed(1)} ms.` +
      (peak.concurrency < knee.concurrency
        ? ` Throughput had already peaked at concurrency ${peak.concurrency}, so between ` +
          `${peak.concurrency} and ${knee.concurrency} the additional callers bought queueing ` +
          `rather than work. The useful operating point is concurrency ${peak.concurrency} — ` +
          `not the level at which latency finally becomes visible, which is where a ` +
          `latency-only reading of this table would put it.`
        : ""),
  );
} else {
  emit(
    `**p95 stayed within 4× of the unloaded baseline across every level tested**, so this ` +
      `sweep did not find the knee. The limit is above concurrency ` +
      `${LEVELS[LEVELS.length - 1]} on this host; raise LOAD_LEVELS to locate it.`,
  );
}
emit("");
emit("## Per-subject limit");
emit("");
if (probeRefusalStatus === null) {
  emit(
    `One identity issued ${PROBE_CEILING} sequential requests without being refused. That ` +
      `contradicts the 60/min per-subject allowance in \`shared/security.ts\` and should be ` +
      `investigated before this figure is quoted anywhere.`,
  );
} else {
  emit(
    `**A single subject is served ${servedBeforeRefusal} requests, then receives ` +
      `\`${probeRefusalStatus}\`.** This is the ceiling one API consumer meets, and it arrives ` +
      `far below the concurrency ceiling above — which is the correct ordering: the limiter is ` +
      `meant to bind before the host does.`,
  );
  emit("");
  emit(
    probeRefusalStatus === 429
      ? `\`429\` is the sliding-window limiter at its configured 60 requests per minute per ` +
          `subject. A caller needing more throughput needs more subjects, not a bigger host.`
      : `The refusal was \`${probeRefusalStatus}\` rather than \`429\`. The limiter fails closed, ` +
          `so \`503\` here means Redis was unreachable during the probe and the service rejected ` +
          `rather than silently becoming unlimited.`,
  );
}
emit("");
emit(
  "Non-2xx responses are reported by status rather than merged into an error rate, because " +
    "at high concurrency most of them are the system working: `429` is the sliding-window " +
    "rate limiter, `503` is the limiter refusing to fail open when Redis is saturated. " +
    "Counting those as failures would report a correctly-behaving service as broken.",
);
emit("");
emit(
  "No threshold is enforced. Throughput is a property of the host, so a gate here would " +
    "fail on a busy laptop and pass on an idle one; the figure belongs in the README with " +
    "the hardware named.",
);

try {
  writeFileSync(REPORT_PATH, report.join("\n") + "\n", "utf-8");
  console.log(`\nReport written to ${REPORT_PATH}`);
} catch (error) {
  console.error(`Could not write ${REPORT_PATH}: ${error.message}`);
}
