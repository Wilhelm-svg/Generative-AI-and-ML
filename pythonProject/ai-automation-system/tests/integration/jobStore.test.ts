import { afterAll, beforeAll, beforeEach, describe, expect, it, vi } from "vitest";
import { closeDb, getDbAsync, initDb } from "../../../shared/db.js";
import { MAX_ATTEMPTS, PgJobStore } from "../../src/pgJobStore.js";
import { Processor } from "../../src/processor.js";
import { InMemoryJobQueue } from "../../src/redisQueue.js";
import type { ExtractFn } from "../../src/groq.js";
import type { StructuredOutput } from "../../src/types.js";

// Telemetry is not under test and would write to `request_logs`.
vi.mock("../../../shared/observability.js", () => ({
  withObservability: (
    _metrics: unknown,
    fn: (context: { setUsage: () => void }) => Promise<unknown>,
  ) => fn({ setUsage: () => undefined }),
  logRequest: () => Promise.resolve(),
  computeCost: () => 0,
}));

/**
 * The store, against a real Postgres running the shipped schema.
 *
 * THIS IS THE TEST THAT WAS MISSING.
 *
 * Every statement in this store used to be written against columns that do not
 * exist — `pipeline_type`, `input_text`, `input_json`, `error`, `updated_at` — on a
 * table whose columns are `pipeline`, `payload`, `error_msg`, `started_at` and
 * `completed_at`. It also never supplied `job_id`, which is `TEXT NOT NULL` with no
 * default. Every database operation in the service failed: `/jobs` answered 500 and
 * `/telemetry` answered 500.
 *
 * The 77-test unit suite passed throughout, because it mocked the pool. No amount
 * of mocked-database testing can catch SQL that does not match the schema; only
 * running it against `infra/postgres/init.sql` can. That is the entire reason this
 * layer exists, and the same class of defect had already been found in the planning
 * agent for the same reason.
 *
 * Skips with an actionable message rather than failing when no database is
 * configured, so `npm test` stays runnable on a clean checkout.
 */

const DATABASE_URL = process.env.DATABASE_URL;

const describeIfDb = DATABASE_URL ? describe : describe.skip;

if (!DATABASE_URL) {
  console.warn(
    "[integration] DATABASE_URL is not set — skipping. Start the stack and re-run:\n" +
      "  docker compose up -d postgres\n" +
      "  DATABASE_URL=postgresql://ai:ai_secret@localhost:5432/ai_platform npm run test:integration",
  );
}

const store = new PgJobStore();

const output = (amount: number): StructuredOutput => ({
  pipeline_type: "invoice_extraction",
  confidence: 0.9,
  data: { vendor: "Acme Corp", amount, currency: "USD", date: "2024-03-15", line_items: [] },
  verification: { passed: true, checks: [{ name: "total_present_in_document", passed: true }] },
  usage: { tokensIn: 900, tokensOut: 120, model: "openai/gpt-oss-120b", costUsd: 0.000225 },
});

describeIfDb("PgJobStore against the shipped schema", () => {
  beforeAll(async () => {
    await initDb();
  });

  afterAll(async () => {
    await closeDb();
  });

  beforeEach(async () => {
    // Confined to this suite's own rows so a shared database is not disturbed.
    const db = await getDbAsync();
    await db.query(`DELETE FROM jobs WHERE user_id LIKE 'it-%'`);
  });

  it("creates a job, which the previous implementation could not do at all", async () => {
    const job = await store.createJob({
      userId: "it-alice",
      pipeline: "invoice_extraction",
      inputText: "Vendor: Acme Corp\nTotal: $3000",
    });

    expect(job.job_id).toMatch(/[0-9a-f-]{36}/);
    expect(job.user_id).toBe("it-alice");
    expect(job.pipeline_type).toBe("invoice_extraction");
    expect(job.status).toBe("pending");
    expect(job.attempts).toBe(0);
    expect(job.input_text).toBe("Vendor: Acme Corp\nTotal: $3000");
    // A real timestamp, not "Invalid Date" from casting a string to Date.
    expect(Number.isNaN(Date.parse(job.created_at))).toBe(false);
  });

  it("round-trips a JSON payload", async () => {
    const created = await store.createJob({
      userId: "it-alice",
      pipeline: "email_classification",
      inputJson: { subject: "Refund please", from: "customer@example.com" },
    });

    const read = await store.getJob(created.job_id, "it-alice");
    expect(read?.input_json).toEqual({
      subject: "Refund please",
      from: "customer@example.com",
    });
    expect(read?.input_text).toBeUndefined();
  });

  it("does not return a job to the wrong owner", async () => {
    const created = await store.createJob({
      userId: "it-alice",
      pipeline: "invoice_extraction",
      inputText: "x",
    });

    expect(await store.getJob(created.job_id, "it-mallory")).toBeUndefined();
    expect(await store.getJob(created.job_id, "it-alice")).toBeDefined();
  });

  it("claims a job exactly once when two workers race", async () => {
    // `FOR UPDATE SKIP LOCKED` is the whole reason a duplicated queue entry cannot
    // cause the same job to be processed — and paid for — twice. Asserting it needs
    // real row locks, so it can only be done here.
    const created = await store.createJob({
      userId: "it-alice",
      pipeline: "invoice_extraction",
      inputText: "x",
    });

    const [first, second] = await Promise.all([
      store.claimJob(created.job_id),
      store.claimJob(created.job_id),
    ]);

    const claims = [first, second].filter((job) => job !== undefined);
    expect(claims).toHaveLength(1);
    expect(claims[0]?.status).toBe("processing");
    expect(claims[0]?.attempts).toBe(1);
  });

  it("refuses to re-claim a job that is already processing", async () => {
    // A duplicated queue entry is normal — a retry re-enqueues, and at-least-once
    // delivery is the only thing Redis promises. What must not happen is the same
    // job running twice, which would bill the model twice for one document.
    const created = await store.createJob({
      userId: "it-alice",
      pipeline: "invoice_extraction",
      inputText: "x",
    });

    expect(await store.claimJob(created.job_id)).toBeDefined();
    expect(await store.claimJob(created.job_id)).toBeUndefined();
  });

  it("stamps started_at on claim and completed_at on completion", async () => {
    const created = await store.createJob({
      userId: "it-alice",
      pipeline: "invoice_extraction",
      inputText: "x",
    });
    const claimed = await store.claimJob(created.job_id);
    expect(claimed?.started_at).toBeDefined();

    const completed = await store.completeJob(created.job_id, output(3000));
    expect(completed?.status).toBe("completed");
    expect(completed?.completed_at).toBeDefined();
    // The latency /telemetry reports is derived from these two, so they have to
    // order correctly.
    expect(new Date(completed!.completed_at!).getTime()).toBeGreaterThanOrEqual(
      new Date(completed!.started_at!).getTime(),
    );
  });

  it("stores the structured result as queryable jsonb", async () => {
    const created = await store.createJob({
      userId: "it-alice",
      pipeline: "invoice_extraction",
      inputText: "x",
    });
    await store.claimJob(created.job_id);
    await store.completeJob(created.job_id, output(1445.48));

    const read = await store.getJob(created.job_id, "it-alice");
    expect(read?.result?.data).toMatchObject({ amount: 1445.48, vendor: "Acme Corp" });
    expect(read?.result?.verification?.passed).toBe(true);
    expect(read?.result?.usage?.costUsd).toBeCloseTo(0.000225, 9);

    // jsonb, not text: the column has to be queryable for cost reporting.
    const db = await getDbAsync();
    const { rows } = await db.query(
      `SELECT (result->'usage'->>'costUsd')::numeric AS cost FROM jobs WHERE job_id = $1`,
      [created.job_id],
    );
    expect(Number((rows[0] as { cost: string }).cost)).toBeCloseTo(0.000225, 9);
  });

  it("clears a stale error when a retried job finally succeeds", async () => {
    // The old UPDATE used `COALESCE($4, error)`, so an error could be set but never
    // cleared: a job that failed once and then succeeded kept its failure text.
    const created = await store.createJob({
      userId: "it-alice",
      pipeline: "invoice_extraction",
      inputText: "x",
    });
    await store.claimJob(created.job_id);
    await store.failJob(created.job_id, "upstream 503", { retryable: true });

    const retried = await store.getJob(created.job_id, "it-alice");
    expect(retried?.status).toBe("pending");
    expect(retried?.error).toBe("upstream 503");

    await store.claimJob(created.job_id);
    await store.completeJob(created.job_id, output(10));

    const done = await store.getJob(created.job_id, "it-alice");
    expect(done?.status).toBe("completed");
    expect(done?.error).toBeUndefined();
  });

  it("parks a job as failed once the attempt budget is spent", async () => {
    const created = await store.createJob({
      userId: "it-alice",
      pipeline: "invoice_extraction",
      inputText: "x",
    });

    for (let attempt = 1; attempt <= MAX_ATTEMPTS; attempt++) {
      await store.claimJob(created.job_id);
      await store.failJob(created.job_id, `attempt ${attempt} failed`, { retryable: true });
    }

    const final = await store.getJob(created.job_id, "it-alice");
    // Asked to retry every time, but the SQL enforces the ceiling — so a caller
    // that miscounts cannot loop a job forever.
    expect(final?.status).toBe("failed");
    expect(final?.attempts).toBe(MAX_ATTEMPTS);
  });

  it("recovers a job abandoned by a dead worker", async () => {
    const created = await store.createJob({
      userId: "it-alice",
      pipeline: "invoice_extraction",
      inputText: "x",
    });
    await store.claimJob(created.job_id);

    // Backdate the claim to simulate a worker that died mid-job.
    const db = await getDbAsync();
    await db.query(`UPDATE jobs SET started_at = NOW() - INTERVAL '10 minutes' WHERE job_id = $1`, [
      created.job_id,
    ]);

    const recovered = await store.recoverStalledJobs(60_000);
    expect(recovered.map((job) => job.job_id)).toContain(created.job_id);
    expect((await store.getJob(created.job_id, "it-alice"))?.status).toBe("pending");
  });

  it("leaves a job that is merely in progress alone", async () => {
    const created = await store.createJob({
      userId: "it-alice",
      pipeline: "invoice_extraction",
      inputText: "x",
    });
    await store.claimJob(created.job_id);

    const recovered = await store.recoverStalledJobs(60_000);

    expect(recovered.map((job) => job.job_id)).not.toContain(created.job_id);
    expect((await store.getJob(created.job_id, "it-alice"))?.status).toBe("processing");
  });

  it("lists a caller's own jobs, newest first, and nobody else's", async () => {
    await store.createJob({
      userId: "it-alice",
      pipeline: "invoice_extraction",
      inputText: "first",
    });
    await store.createJob({
      userId: "it-alice",
      pipeline: "email_classification",
      inputText: "second",
    });
    await store.createJob({ userId: "it-bob", pipeline: "invoice_extraction", inputText: "bob's" });

    const jobs = await store.listJobs("it-alice", 10);

    expect(jobs).toHaveLength(2);
    expect(jobs.every((job) => job.user_id === "it-alice")).toBe(true);
    expect(new Date(jobs[0].created_at).getTime()).toBeGreaterThanOrEqual(
      new Date(jobs[1].created_at).getTime(),
    );
  });

  it("counts by status across every state", async () => {
    const pending = await store.createJob({
      userId: "it-alice",
      pipeline: "invoice_extraction",
      inputText: "a",
    });
    const done = await store.createJob({
      userId: "it-alice",
      pipeline: "invoice_extraction",
      inputText: "b",
    });
    await store.claimJob(done.job_id);
    await store.completeJob(done.job_id, output(1));

    const counts = await store.countByStatus();

    expect(counts.pending).toBeGreaterThanOrEqual(1);
    expect(counts.completed).toBeGreaterThanOrEqual(1);
    // Every status is present as a key even with no rows, so a dashboard reading
    // `counts.failed` gets 0 rather than undefined.
    expect(Object.keys(counts).sort()).toEqual(["completed", "failed", "pending", "processing"]);
    expect(pending.status).toBe("pending");
  });

  it("accepts the status values the schema's CHECK constraint permits", async () => {
    // The constraint is `status IN ('pending','processing','completed','failed')`.
    // A service-side status the constraint rejects would fail only at runtime.
    const created = await store.createJob({
      userId: "it-alice",
      pipeline: "invoice_extraction",
      inputText: "x",
    });
    await expect(store.claimJob(created.job_id)).resolves.toBeDefined();
    await expect(store.failJob(created.job_id, "x", { retryable: false })).resolves.toBeDefined();

    const other = await store.createJob({
      userId: "it-alice",
      pipeline: "invoice_extraction",
      inputText: "x",
    });
    await store.claimJob(other.job_id);
    await expect(store.completeJob(other.job_id, output(1))).resolves.toBeDefined();
  });

  it("returns a pending job whose queue entry was lost", async () => {
    // An enqueue that failed, or a Redis flush, leaves a `pending` row nothing
    // will ever dequeue. The sweep has to hand it back for re-enqueue.
    const lost = await store.createJob({
      userId: "it-alice",
      pipeline: "invoice_extraction",
      inputText: "x",
    });
    const fresh = await store.createJob({
      userId: "it-alice",
      pipeline: "invoice_extraction",
      inputText: "y",
    });
    const db = await getDbAsync();
    await db.query(`UPDATE jobs SET created_at = NOW() - INTERVAL '10 minutes' WHERE job_id = $1`, [
      lost.job_id,
    ]);

    const recovered = (await store.recoverStalledJobs(60_000)).map((job) => job.job_id);

    expect(recovered).toContain(lost.job_id);
    expect(recovered).not.toContain(fresh.job_id);
    expect((await store.getJob(lost.job_id, "it-alice"))?.status).toBe("pending");
  });

  it("fails a job whose worker died during its final attempt", async () => {
    // `attempts` increments on claim, so this row is `processing` with the budget
    // spent. The requeue skips it, and before the fix nothing else matched it.
    const created = await store.createJob({
      userId: "it-alice",
      pipeline: "invoice_extraction",
      inputText: "x",
    });
    const db = await getDbAsync();
    await db.query(
      `UPDATE jobs SET status = 'processing', attempts = $2,
                       started_at = NOW() - INTERVAL '10 minutes'
       WHERE job_id = $1`,
      [created.job_id, MAX_ATTEMPTS],
    );

    const recovered = await store.recoverStalledJobs(60_000);

    expect(recovered.map((job) => job.job_id)).not.toContain(created.job_id);
    const read = await store.getJob(created.job_id, "it-alice");
    expect(read?.status).toBe("failed");
    expect(read?.error).toBe("worker lost during final attempt");
    expect(read?.completed_at).toBeDefined();
  });

  it("neither claims nor sweeps a retry still inside its backoff", async () => {
    // A 429 used to be re-queued at once, so all three attempts landed in one
    // rate-limit window. `run_after` is the delay, and it has to bind both paths a
    // job can take back to a worker: the claim and the pending-job sweep.
    const created = await store.createJob({
      userId: "it-alice",
      pipeline: "invoice_extraction",
      inputText: "x",
    });
    await store.claimJob(created.job_id);
    const failed = await store.failJob(created.job_id, "429", {
      retryable: true,
      retryAfterMs: 600_000,
    });
    expect(failed?.status).toBe("pending");

    // Old enough that the sweep would take it, were it not for `run_after`.
    const db = await getDbAsync();
    await db.query(
      `UPDATE jobs SET created_at = NOW() - INTERVAL '1 hour',
                       started_at = NOW() - INTERVAL '1 hour'
       WHERE job_id = $1`,
      [created.job_id],
    );

    expect(await store.claimJob(created.job_id)).toBeUndefined();
    const swept = await store.recoverStalledJobs(60_000);
    expect(swept.map((job) => job.job_id)).not.toContain(created.job_id);
    expect((await store.getJob(created.job_id, "it-alice"))?.status).toBe("pending");
  });

  it("claims and sweeps a retry once its backoff has elapsed", async () => {
    const created = await store.createJob({
      userId: "it-alice",
      pipeline: "invoice_extraction",
      inputText: "x",
    });
    await store.claimJob(created.job_id);
    await store.failJob(created.job_id, "429", { retryable: true, retryAfterMs: 600_000 });

    // Due, and long enough ago that the process which would have re-queued it is
    // presumed gone: the sweep is what recovers it.
    const db = await getDbAsync();
    await db.query(`UPDATE jobs SET run_after = NOW() - INTERVAL '10 minutes' WHERE job_id = $1`, [
      created.job_id,
    ]);

    const swept = await store.recoverStalledJobs(60_000);
    expect(swept.map((job) => job.job_id)).toContain(created.job_id);

    const claimed = await store.claimJob(created.job_id);
    expect(claimed?.status).toBe("processing");
    expect(claimed?.attempts).toBe(2);
  });

  it("does not delay a job that is parked as failed", async () => {
    const created = await store.createJob({
      userId: "it-alice",
      pipeline: "invoice_extraction",
      inputText: "x",
    });
    await store.claimJob(created.job_id);
    await store.failJob(created.job_id, "bad key", { retryable: false, retryAfterMs: 600_000 });

    const db = await getDbAsync();
    const { rows } = await db.query(`SELECT run_after FROM jobs WHERE job_id = $1`, [
      created.job_id,
    ]);
    expect((rows[0] as { run_after: unknown }).run_after).toBeNull();
  });

  it("does not let a worker that lost its claim overwrite the new owner's result", async () => {
    const created = await store.createJob({
      userId: "it-alice",
      pipeline: "invoice_extraction",
      inputText: "x",
    });
    await store.claimJob(created.job_id);
    await store.completeJob(created.job_id, output(1));

    // The first worker finally finishes, after the job already completed.
    expect(await store.completeJob(created.job_id, output(999))).toBeUndefined();
    expect(await store.failJob(created.job_id, "late", { retryable: true })).toBeUndefined();

    const read = await store.getJob(created.job_id, "it-alice");
    expect(read?.status).toBe("completed");
    expect(read?.result?.data).toMatchObject({ amount: 1 });
    expect(read?.error).toBeUndefined();
  });

  it("accepts every pipeline type the service can dispatch", async () => {
    for (const pipeline of [
      "invoice_extraction",
      "email_classification",
      "support_ticket_categorization",
    ] as const) {
      const job = await store.createJob({ userId: "it-alice", pipeline, inputText: "x" });
      expect(job.pipeline_type).toBe(pipeline);
    }
  });
});

const classification: ExtractFn = () =>
  Promise.resolve({
    data: {
      category: "complaint",
      intent: "request",
      urgency: "high",
      sender: "customer@example.com",
      summary: "refund",
    },
    tokensIn: 1,
    tokensOut: 1,
    model: "openai/gpt-oss-120b",
  });

describeIfDb("worker shutdown and re-runs against the shipped schema", () => {
  beforeAll(async () => {
    await initDb();
  });

  afterAll(async () => {
    await closeDb();
  });

  beforeEach(async () => {
    const db = await getDbAsync();
    await db.query(`DELETE FROM jobs WHERE user_id LIKE 'it-%'`);
  });

  it("returns an aborted in-flight job to pending at once, and another worker finishes it", async () => {
    vi.spyOn(console, "warn").mockImplementation(() => undefined);
    const created = await store.createJob({
      userId: "it-shutdown",
      pipeline: "email_classification",
      inputText: "From: customer@example.com\nI want a refund.",
    });
    const queue = new InMemoryJobQueue();
    let started = false;
    const parked: ExtractFn = (_prompt, _text, options) =>
      new Promise((_, reject) => {
        started = true;
        options?.signal?.addEventListener("abort", () => reject(options.signal?.reason), {
          once: true,
        });
      });

    const first = new Processor(store, queue, { extract: parked });
    first.start();
    await queue.enqueue(created.job_id);
    await vi.waitFor(() => expect(started).toBe(true));

    const begun = Date.now();
    await first.stop();
    expect(Date.now() - begun).toBeLessThan(2_000);

    // Recorded as a retryable failure, claimable immediately, and back on the queue.
    const returned = await store.getJob(created.job_id, "it-shutdown");
    expect(returned?.status).toBe("pending");
    expect(returned?.error).toBe("worker shutdown");
    expect(returned?.attempts).toBe(1);
    expect(await queue.depth()).toBe(1);

    const keys: (string | undefined)[] = [];
    const second = new Processor(store, queue, {
      extract: classification,
      sendEmail: (request) => {
        keys.push(request.idempotencyKey);
        return Promise.resolve({ sent: true });
      },
    });
    second.start();
    await vi.waitFor(
      async () => {
        expect((await store.getJob(created.job_id, "it-shutdown"))?.status).toBe("completed");
      },
      { timeout: 5_000 },
    );
    await second.stop();

    expect(keys).toEqual([`email-reply/${created.job_id}/email_classification`]);
  });

  it("sends the same email idempotency key when a job is re-run after a failed completion write", async () => {
    // The crash window the fix is for: the email has gone out, then `completeJob`
    // fails, so the row is retried and the pipeline runs again. Resend deduplicates
    // on the key; what this proves is that the second attempt presents the same one.
    vi.spyOn(console, "warn").mockImplementation(() => undefined);
    const created = await store.createJob({
      userId: "it-rerun",
      pipeline: "email_classification",
      inputText: "From: customer@example.com\nI want a refund.",
    });
    const keys: (string | undefined)[] = [];
    let failNextCompletion = true;
    const flaky = Object.create(store) as PgJobStore;
    flaky.completeJob = (jobId, result) => {
      if (failNextCompletion) {
        failNextCompletion = false;
        return Promise.reject(new Error("connection terminated"));
      }
      return store.completeJob(jobId, result);
    };
    const processor = new Processor(flaky, new InMemoryJobQueue(), {
      extract: classification,
      sendEmail: (request) => {
        keys.push(request.idempotencyKey);
        return Promise.resolve({ sent: true });
      },
    });

    await processor.processJob(created.job_id);
    const afterCrash = await store.getJob(created.job_id, "it-rerun");
    expect(afterCrash?.status).toBe("pending");
    expect(afterCrash?.error).toMatch(/connection terminated/);

    // What the sweep does once the backoff has passed.
    const db = await getDbAsync();
    await db.query(`UPDATE jobs SET run_after = NULL WHERE job_id = $1`, [created.job_id]);
    await processor.processJob(created.job_id);

    expect((await store.getJob(created.job_id, "it-rerun"))?.status).toBe("completed");
    expect(keys).toHaveLength(2);
    expect(keys[0]).toBe(`email-reply/${created.job_id}/email_classification`);
    expect(keys[1]).toBe(keys[0]);
  });
});
