import { beforeEach, describe, expect, it, vi } from "vitest";

/**
 * The SQL, asserted against a recording client.
 *
 * This file exists because of the defect it now prevents. Every statement in this
 * store was written against columns that do not exist: it inserted into
 * `pipeline_type`, `input_text` and `input_json`, and updated `error` and
 * `updated_at`, on a table whose columns are `pipeline`, `payload`, `error_msg`,
 * `started_at` and `completed_at`. It also never supplied `job_id`, which is
 * `TEXT NOT NULL` with no default. Every database operation in the service failed,
 * `/jobs` answered 500, `/telemetry` answered 500 — and the entire unit suite
 * passed, because it mocked the pool without looking at the SQL.
 *
 * Asserting column names in a unit test is unusual and deliberate. The integration
 * suite catches this properly by running against `infra/postgres/init.sql`, and it
 * is the real guard; these tests make the same mistake fail in milliseconds
 * without a database, which is what keeps it from being reintroduced.
 */

interface RecordedQuery {
  sql: string;
  values: unknown[];
}

const queries: RecordedQuery[] = [];
let responses: Record<string, unknown>[][] = [];

const client = {
  query: (sql: string, values?: unknown[]) => {
    queries.push({ sql, values: values ?? [] });
    return Promise.resolve({ rows: responses.shift() ?? [] });
  },
};

vi.mock("../../shared/db.js", () => ({
  getDbAsync: () => Promise.resolve(client),
  transaction: (fn: (c: typeof client) => Promise<unknown>) => fn(client),
}));

const { MAX_ATTEMPTS, PgJobStore } = await import("./pgJobStore.js");

/** Columns that exist in infra/postgres/init.sql, and the ones that never did. */
const REAL_COLUMNS = ["job_id", "user_id", "pipeline", "payload", "status", "error_msg"];
const PHANTOM_COLUMNS = ["pipeline_type", "input_text", "input_json", "updated_at"];

const row = (overrides: Record<string, unknown> = {}): Record<string, unknown> => ({
  job_id: "job-1",
  user_id: "alice",
  pipeline: "invoice_extraction",
  payload: { input_text: "Total: $100" },
  status: "pending",
  result: null,
  error_msg: null,
  attempts: 0,
  created_at: new Date("2026-01-01T00:00:00.000Z"),
  started_at: null,
  completed_at: null,
  ...overrides,
});

const store = new PgJobStore();

beforeEach(() => {
  queries.length = 0;
  responses = [];
});

describe("column names match the shipped schema", () => {
  it("never references a column the schema does not have", async () => {
    responses = [
      [row()],
      [row()],
      [row()],
      [row()],
      [row()],
      [row()],
      [{ status: "pending", count: 1 }],
    ];

    await store.createJob({ userId: "alice", pipeline: "invoice_extraction", inputText: "x" });
    await store.getJob("job-1", "alice");
    await store.claimJob("job-1");
    await store.completeJob("job-1", {
      pipeline_type: "invoice_extraction",
      confidence: 1,
      data: { vendor: "A", amount: 1, currency: "USD", date: "2024-01-01", line_items: [] },
    });
    await store.failJob("job-1", "boom", { retryable: true });
    await store.listJobs("alice");
    await store.countByStatus();

    const allSql = queries.map((query) => query.sql).join("\n");
    for (const phantom of PHANTOM_COLUMNS) {
      // A word-boundary match so `pipeline` does not count as `pipeline_type`.
      expect(new RegExp(`\\b${phantom}\\b`).test(allSql), `referenced ${phantom}`).toBe(false);
    }
    for (const real of REAL_COLUMNS) {
      expect(allSql).toContain(real);
    }
  });
});

describe("createJob", () => {
  it("supplies a job_id, because the column has no default", async () => {
    responses = [[row()]];
    await store.createJob({
      userId: "alice",
      pipeline: "invoice_extraction",
      inputText: "Total: $100",
    });

    const [insert] = queries;
    expect(insert.sql).toMatch(/INSERT INTO jobs/);
    // The previous insert omitted job_id entirely against a NOT NULL column.
    expect(insert.sql).toMatch(/gen_random_uuid\(\)/);
    expect(insert.values).toEqual(["alice", "invoice_extraction", expect.any(String)]);
  });

  it("folds the input into the payload document", async () => {
    responses = [[row()]];
    await store.createJob({
      userId: "alice",
      pipeline: "email_classification",
      inputJson: { subject: "hi" },
    });

    const payload = JSON.parse(String(queries[0].values[2])) as Record<string, unknown>;
    expect(payload).toEqual({ input_json: { subject: "hi" } });
    // An absent field is omitted rather than written as null, so the document says
    // what was supplied rather than what was not.
    expect(payload).not.toHaveProperty("input_text");
  });

  it("returns the row mapped to the service's shape", async () => {
    responses = [[row({ payload: { input_text: "Total: $100" } })]];
    const job = await store.createJob({
      userId: "alice",
      pipeline: "invoice_extraction",
      inputText: "Total: $100",
    });

    expect(job).toMatchObject({
      job_id: "job-1",
      user_id: "alice",
      pipeline_type: "invoice_extraction",
      status: "pending",
      attempts: 0,
      input_text: "Total: $100",
      created_at: "2026-01-01T00:00:00.000Z",
    });
  });
});

describe("getJob", () => {
  it("constrains by owner when one is given", async () => {
    responses = [[row()]];
    await store.getJob("job-1", "alice");

    expect(queries[0].sql).toMatch(/WHERE job_id = \$1 AND user_id = \$2/);
    expect(queries[0].values).toEqual(["job-1", "alice"]);
  });

  it("reads without an owner only when none is given, for the worker", async () => {
    responses = [[row()]];
    await store.getJob("job-1");

    // `user_id` is still in the SELECT list — it is a column of the row. What must
    // be absent is the WHERE constraint on it.
    expect(queries[0].sql).toMatch(/WHERE job_id = \$1\s*$/);
    expect(queries[0].values).toEqual(["job-1"]);
  });

  it("returns undefined for a row that does not exist", async () => {
    responses = [[]];
    expect(await store.getJob("nope", "alice")).toBeUndefined();
  });
});

describe("claimJob", () => {
  it("claims atomically and counts the attempt", async () => {
    responses = [[row({ status: "processing", attempts: 1 })]];
    const job = await store.claimJob("job-1");

    const [claim] = queries;
    // SKIP LOCKED is what makes a second worker skip rather than block or
    // duplicate. Without it, two workers can run the same job and bill twice.
    expect(claim.sql).toMatch(/FOR UPDATE SKIP LOCKED/);
    expect(claim.sql).toMatch(/attempts = attempts \+ 1/);
    expect(claim.sql).toMatch(/started_at = NOW\(\)/);
    expect(job?.attempts).toBe(1);
  });

  it("returns undefined when another worker already holds the job", async () => {
    responses = [[]];
    expect(await store.claimJob("job-1")).toBeUndefined();
  });
});

describe("completeJob and failJob", () => {
  it("clears a stale error on success", async () => {
    // The old UPDATE used `COALESCE($4, error)`, so a message could be set but
    // never cleared: a job that failed and then succeeded on retry kept its error.
    responses = [[row({ status: "completed" })]];
    await store.completeJob("job-1", {
      pipeline_type: "invoice_extraction",
      confidence: 0.9,
      data: { vendor: "A", amount: 1, currency: "USD", date: "2024-01-01", line_items: [] },
    });

    expect(queries[0].sql).toMatch(/error_msg = NULL/);
    expect(queries[0].sql).toMatch(/completed_at = NOW\(\)/);
  });

  it("returns a retryable failure to pending, bounded by the attempt budget", async () => {
    responses = [[row({ status: "pending" })]];
    await store.failJob("job-1", "upstream down", { retryable: true });

    const [update] = queries;
    expect(update.values[1]).toBe("pending");
    expect(update.values[2]).toBe(MAX_ATTEMPTS);
    // The budget is enforced in SQL, so a caller that miscounts cannot loop a job
    // forever.
    expect(update.sql).toMatch(/CASE WHEN attempts >= \$3 THEN 'failed'/);
  });

  it("parks a non-retryable failure immediately", async () => {
    responses = [[row({ status: "failed" })]];
    await store.failJob("job-1", "bad key", { retryable: false });
    expect(queries[0].values[1]).toBe("failed");
  });

  it("bounds the stored reason so one error cannot fill the column", async () => {
    responses = [[row()]];
    await store.failJob("job-1", "x".repeat(10_000), { retryable: false });
    expect(String(queries[0].values[3])).toHaveLength(2000);
  });
});

describe("listing and recovery", () => {
  it("scopes a listing to its owner and clamps the limit", async () => {
    for (const [requested, expected] of [
      [20, 20],
      [500, 200],
      [0, 20],
      [-1, 20],
      [1.5, 20],
    ] as const) {
      queries.length = 0;
      responses = [[]];
      await store.listJobs("alice", requested);
      expect(queries[0].values, String(requested)).toEqual(["alice", expected]);
    }
  });

  it("re-queues only jobs that are actually stalled and still have attempts left", async () => {
    // Statements run in order: fail the exhausted, read lost pending, re-queue.
    responses = [[], [], [row({ status: "pending" })]];
    const recovered = await store.recoverStalledJobs(120_000);

    const sweep = queries[2];
    expect(sweep.sql).toMatch(/status = 'processing'/);
    expect(sweep.sql).toMatch(/attempts < \$2/);
    expect(sweep.values).toEqual([120_000, MAX_ATTEMPTS]);
    expect(recovered).toHaveLength(1);
  });

  it("refuses an implausibly small stall window", async () => {
    // A tiny window would re-queue jobs that are merely in progress, so the floor
    // stops a misconfiguration from duplicating live work.
    responses = [[]];
    await store.recoverStalledJobs(5);
    expect(queries[0].values[0]).toBe(1000);
  });

  it("reports zero for statuses with no rows rather than omitting them", async () => {
    // A caller reading `jobs.failed` should get 0, not undefined.
    responses = [[{ status: "completed", count: 7 }]];
    expect(await store.countByStatus()).toEqual({
      pending: 0,
      processing: 0,
      completed: 7,
      failed: 0,
    });
  });
});

describe("row mapping", () => {
  it("accepts a timestamp the driver returned as a string", async () => {
    // The previous mapper did `row.created_at as Date` and called `.toISOString()`
    // on it, which throws when the driver hands back a string — which it does,
    // depending on the column type and parser configuration.
    responses = [[row({ created_at: "2026-01-01 00:00:00+00" })]];
    const job = await store.getJob("job-1", "alice");
    expect(job?.created_at).toBe("2026-01-01T00:00:00.000Z");
  });

  it("leaves an unparseable timestamp intact rather than emitting Invalid Date", async () => {
    responses = [[row({ created_at: "not a timestamp" })]];
    const job = await store.getJob("job-1", "alice");
    expect(job?.created_at).toBe("not a timestamp");
  });

  it("maps absent optional columns to undefined, not null", async () => {
    responses = [[row()]];
    const job = await store.getJob("job-1", "alice");
    expect(job?.error).toBeUndefined();
    expect(job?.result).toBeUndefined();
    expect(job?.started_at).toBeUndefined();
    expect(job?.completed_at).toBeUndefined();
  });
});
