/**
 * Integration tests against a real Postgres + the shipped schema.
 *
 * These exist because of a specific failure they would have caught immediately:
 * the service inserted `success`, `summary`, `latency_ms` and `model_used` into
 * `agent_runs`, none of which existed in `infra/postgres/init.sql`. The insert
 * was wrapped in a try/catch that logged and continued, so every run appeared to
 * succeed while nothing was ever persisted — `/runs` and `/telemetry` were
 * permanently empty and no test noticed, because every test mocked the database.
 *
 * The rule this encodes: SQL is verified against the schema that ships, not
 * against a mock that agrees with the code.
 *
 *   docker compose up -d postgres            # from pythonProject/
 *   DATABASE_URL=postgresql://ai:ai_secret@localhost:5432/ai_platform \
 *     npm run test:integration
 */

import { afterAll, beforeAll, describe, expect, it, vi } from "vitest";
import { randomUUID } from "node:crypto";
import type { AddressInfo } from "node:net";
import type { Server } from "node:http";
import { closeDb, getDbAsync, initDb } from "../../../shared/db.js";
import { logRequest } from "../../../shared/observability.js";
import { generateToken } from "../../src/auth.js";
import { HttpError } from "../../src/errors.js";
import { createAgentServer, RunTracker } from "../../src/server.js";
import type { AgentResult } from "../../src/types.js";

const hasDatabase = Boolean(process.env.DATABASE_URL);
const describeIntegration = hasDatabase ? describe : describe.skip;

if (!hasDatabase) {
  console.error(
    "[integration] DATABASE_URL is not set — skipping. To run these:\n" +
      "  docker compose up -d postgres\n" +
      "  DATABASE_URL=postgresql://ai:ai_secret@localhost:5432/ai_platform npm run test:integration",
  );
}

/** Unique per run, so repeated runs neither collide nor read each other's rows. */
const owner = `integration-agent-${Date.now()}`;
const other = `${owner}-other`;

let server: Server;
let baseUrl: string;

/**
 * The planner and tools are substituted, so these tests need no Groq key and no
 * network. What is real is the HTTP layer, the SQL and the schema.
 */
const agentOutcome: { current: AgentResult } = {
  current: {
    success: true,
    summary: "Completed 1 step(s). Final output: {}",
    plannedSteps: 1,
    logs: [{ timestamp: new Date().toISOString(), event: "summary", message: "done" }],
    usage: { tokensIn: 100, tokensOut: 25, model: "openai/gpt-oss-120b" },
  },
};

beforeAll(async () => {
  if (!hasDatabase) return;

  await initDb();

  // Fail loudly rather than silently testing nothing if the schema is missing.
  const db = await getDbAsync();
  const { rows } = await db.query(
    `SELECT COUNT(*)::int AS present FROM information_schema.tables
     WHERE table_name IN ('agent_runs','request_logs')`,
  );
  if (Number((rows[0] as { present: number }).present) < 2) {
    throw new Error(
      "agent_runs/request_logs are missing. Apply infra/postgres/init.sql before running.",
    );
  }

  server = createAgentServer({
    runAgent: () => Promise.resolve(agentOutcome.current),
    toolNames: () => ["calculator", "http-api", "search"],
  });
  await new Promise<void>((resolve) => server.listen(0, resolve));
  baseUrl = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
});

afterAll(async () => {
  if (!hasDatabase) return;

  const db = await getDbAsync();
  await db.query(`DELETE FROM agent_runs WHERE user_id LIKE $1`, [`${owner}%`]);
  await db.query(`DELETE FROM request_logs WHERE user_id LIKE $1`, [`${owner}%`]);

  await new Promise<void>((resolve) => server.close(() => resolve()));
  await closeDb();
});

const call = (
  method: string,
  path: string,
  options: { body?: unknown; token?: string } = {},
): Promise<Response> =>
  fetch(`${baseUrl}${path}`, {
    method,
    headers: {
      ...(options.body === undefined ? {} : { "Content-Type": "application/json" }),
      ...(options.token ? { Authorization: `Bearer ${options.token}` } : {}),
    },
    body: options.body === undefined ? undefined : JSON.stringify(options.body),
  });

const tokenFor = (userId: string, role: "admin" | "user" = "user"): string =>
  generateToken({ userId, role });

describeIntegration("run persistence", () => {
  it("writes a row that satisfies every schema constraint", async () => {
    const response = await call("POST", "/run", {
      body: { task: "persist this run" },
      token: tokenFor(owner),
    });
    expect(response.status).toBe(200);

    const requestId = response.headers.get("x-request-id");
    expect(requestId).toBeTruthy();
    const { runId } = (await response.json()) as { runId: string };

    // The row is written before and finalised before the response, so no polling
    // is needed; `waitForRun` is kept for the rows inserted by other tests.
    const row = await waitForRun(requestId!);

    // These four columns did not exist when the insert was written, which is why
    // no run had ever been stored.
    expect(row.success).toBe(true);
    expect(row.summary).toContain("Completed 1 step");
    expect(Number(row.latency_ms)).toBeGreaterThanOrEqual(0);
    expect(row.model_used).toBeTruthy();

    // run_id is UNIQUE NOT NULL and status is CHECK-constrained; a mismatch on
    // either would have rejected the insert outright.
    expect(row.run_id).toBe(runId);
    expect(row.request_id).toBe(requestId);
    expect(row.status).toBe("completed");
    expect(row.user_id).toBe(owner);
    // The audit trail has to survive the JSONB round trip.
    expect(Array.isArray(row.steps)).toBe(true);
  });

  it("records a failed run as status 'failed' with the error", async () => {
    agentOutcome.current = {
      success: false,
      error: "Tool 'search' returned no output",
      failedStep: 0,
      plannedSteps: 2,
      logs: [],
    };

    const response = await call("POST", "/run", {
      body: { task: "this one fails" },
      token: tokenFor(owner),
    });
    // A failed step is a run outcome, not a transport error.
    expect(response.status).toBe(200);

    const row = await waitForRun(response.headers.get("x-request-id")!);
    expect(row.status).toBe("failed");
    expect(row.success).toBe(false);
    expect(row.error_msg).toMatch(/returned no output/);

    agentOutcome.current = { ...agentOutcome.current, success: true, error: undefined };
  });

  it("satisfies the status CHECK constraint for both outcomes", async () => {
    // The constraint only permits pending/running/completed/failed. Mapping a
    // boolean onto it incorrectly would fail at insert time, silently.
    const db = await getDbAsync();
    const { rows } = await db.query(
      `SELECT DISTINCT status FROM agent_runs WHERE user_id LIKE $1`,
      [`${owner}%`],
    );
    const statuses = rows.map((row) => (row as { status: string }).status);
    expect(statuses.every((status) => ["completed", "failed"].includes(status))).toBe(true);
  });
});

describeIntegration("tenant scoping", () => {
  it("returns only the caller's own runs", async () => {
    agentOutcome.current = { ...agentOutcome.current, success: true, error: undefined };

    await call("POST", "/run", { body: { task: "mine" }, token: tokenFor(owner) });
    await call("POST", "/run", { body: { task: "theirs" }, token: tokenFor(other) });
    await new Promise((resolve) => setTimeout(resolve, 300));

    const body = (await (await call("GET", "/runs", { token: tokenFor(owner) })).json()) as {
      userId: string;
      runs: { task: string }[];
    };

    expect(body.userId).toBe(owner);
    // Without the WHERE user_id filter this leaks another tenant's task text.
    expect(body.runs.some((run) => run.task === "theirs")).toBe(false);
    expect(body.runs.some((run) => run.task === "mine")).toBe(true);
  });
});

describeIntegration("telemetry correlation", () => {
  it("joins agent_runs to request_logs on the correlation id", async () => {
    // The join is the whole reason request_id exists on both tables: token usage
    // and computed cost live in request_logs, and /telemetry used to report
    // hardcoded zeros instead.
    const requestId = randomUUID();
    await logRequest({
      project: "ai-planning-agent",
      endpoint: "/run",
      userId: owner,
      requestId,
      latencyMs: 1234,
      tokensIn: 1_000_000,
      tokensOut: 0,
      model: "openai/gpt-oss-120b",
      status: "success",
    });

    const db = await getDbAsync();
    await db.query(
      `INSERT INTO agent_runs
         (run_id, request_id, user_id, task, status, success, latency_ms, model_used)
       VALUES ($1,$1,$2,$3,'completed',TRUE,1234,'openai/gpt-oss-120b')`,
      [requestId, owner, "joined run"],
    );

    const body = (await (
      await call("GET", "/telemetry", { token: tokenFor(owner, "admin") })
    ).json()) as { runs: { requestId: string; tokensIn: number; costUsd: number }[] };

    const joined = body.runs.find((run) => run.requestId === requestId);
    expect(joined).toBeDefined();
    expect(joined!.tokensIn).toBe(1_000_000);
    // 1M input tokens of gpt-oss-120b at $0.15/1M.
    expect(joined!.costUsd).toBeCloseTo(0.15, 4);
  });

  it("refuses telemetry to a non-admin", async () => {
    expect((await call("GET", "/telemetry", { token: tokenFor(owner) })).status).toBe(403);
  });
});

describeIntegration("readiness", () => {
  it("reports the database as connected and lists the registered tools", async () => {
    const body = (await (await call("GET", "/status")).json()) as Record<string, unknown>;
    expect(body).toMatchObject({ status: "ok", database: "connected" });
    expect(body.tools).toEqual(["calculator", "http-api", "search"]);
  });
});

/**
 * The audit row's lifecycle, against the shipped schema.
 *
 * What the unit tests cannot show is that the 'running' status satisfies the
 * CHECK constraint, that the row is really visible before the agent executes,
 * and that a real insert failure refuses the run. These use a server whose
 * agent the test controls, with the real database behind it.
 */
describeIntegration("run audit lifecycle", () => {
  let lifecycleServer: Server;
  let lifecycleUrl: string;
  let tracker: RunTracker;
  let behaviour: (task: string) => Promise<AgentResult>;
  const agentCalls: string[] = [];

  const okRun: AgentResult = {
    success: true,
    summary: "Completed 1 step(s). Final output: 4",
    plannedSteps: 1,
    logs: [
      { timestamp: new Date().toISOString(), event: "plan", message: "Plan with 1 step(s)" },
      {
        timestamp: new Date().toISOString(),
        event: "step_end",
        stepIndex: 0,
        toolName: "calculator",
      },
    ],
  };

  beforeAll(async () => {
    tracker = new RunTracker();
    lifecycleServer = createAgentServer(
      {
        runAgent: (task) => {
          agentCalls.push(task);
          return behaviour(task);
        },
        toolNames: () => [],
      },
      tracker,
    );
    await new Promise<void>((resolve) => lifecycleServer.listen(0, resolve));
    lifecycleUrl = `http://127.0.0.1:${(lifecycleServer.address() as AddressInfo).port}`;
  });

  afterAll(async () => {
    lifecycleServer.closeAllConnections();
    await new Promise<void>((resolve) => lifecycleServer.close(() => resolve()));
  });

  const run = (task: string, userId = owner): Promise<Response> =>
    fetch(`${lifecycleUrl}/run`, {
      method: "POST",
      headers: { "Content-Type": "application/json", Authorization: `Bearer ${tokenFor(userId)}` },
      body: JSON.stringify({ task }),
    });

  const rowFor = async (runId: string): Promise<Record<string, unknown>> => {
    const db = await getDbAsync();
    const { rows } = await db.query(`SELECT * FROM agent_runs WHERE run_id = $1`, [runId]);
    return rows[0] as Record<string, unknown>;
  };

  it("has a 'running' row visible before the agent executes, then finalises it", async () => {
    const task = `lifecycle-running-${randomUUID()}`;
    let during: Record<string, unknown> | undefined;
    behaviour = async () => {
      const db = await getDbAsync();
      const { rows } = await db.query(`SELECT * FROM agent_runs WHERE task = $1`, [task]);
      during = rows[0] as Record<string, unknown>;
      return okRun;
    };

    const response = await run(task);
    const body = (await response.json()) as { runId: string; auditRecorded: boolean };

    // 'running' passes the CHECK constraint, and the row existed while the agent ran.
    expect(during).toBeDefined();
    expect(during).toMatchObject({ status: "running", user_id: owner, run_id: body.runId });
    expect(during!.success).toBeNull();
    expect(during!.completed_at).toBeNull();

    expect(response.status).toBe(200);
    expect(body.auditRecorded).toBe(true);
    const row = await rowFor(body.runId);
    expect(row).toMatchObject({ status: "completed", success: true });
    expect(row.completed_at).not.toBeNull();
    expect(row.summary).toContain("Completed 1 step");
    expect(Number(row.latency_ms)).toBeGreaterThanOrEqual(0);
    // The steps column holds the audit trail, round-tripped through JSONB.
    expect((row.steps as { event: string }[]).map((entry) => entry.event)).toEqual([
      "plan",
      "step_end",
    ]);
  });

  it("finalises the row as failed when the agent throws", async () => {
    const task = `lifecycle-throws-${randomUUID()}`;
    behaviour = () => Promise.reject(new Error("tool exploded"));

    const response = await run(task);
    const body = (await response.json()) as { runId: string; code: string; auditRecorded: boolean };

    expect(response.status).toBe(500);
    expect(body).toMatchObject({ code: "internal_error", auditRecorded: true });
    expect(await rowFor(body.runId)).toMatchObject({
      status: "failed",
      success: false,
      error_msg: "tool exploded",
    });
  });

  it("answers a planner failure with its documented status and records the run as failed", async () => {
    const cases: [HttpError, number][] = [
      [new HttpError(502, "invalid_plan", "Planner returned a plan with no steps"), 502],
      [new HttpError(503, "llm_circuit_open", "The planner circuit is open"), 503],
      [new HttpError(429, "llm_rate_limited", "Groq API error 429"), 429],
    ];

    for (const [error, status] of cases) {
      behaviour = () => Promise.reject(error);
      const response = await run(`lifecycle-planner-${error.code}-${randomUUID()}`);
      const body = (await response.json()) as { runId: string; code: string };

      expect(response.status, error.code).toBe(status);
      expect(body.code).toBe(error.code);
      expect(await rowFor(body.runId), error.code).toMatchObject({
        status: "failed",
        error_msg: error.message,
      });
    }
  });

  it("refuses the run with 503 and executes nothing when the audit row cannot be inserted", async () => {
    // A real failure rather than a mock: Postgres rejects a NUL in a text column,
    // and the server's own validation lets one through.
    const task = `lifecycle-nul-${randomUUID()}\u0000`;
    const callsBefore = agentCalls.length;
    behaviour = () => Promise.resolve(okRun);

    const response = await run(task);

    expect(response.status).toBe(503);
    expect(await response.json()).toMatchObject({ code: "audit_unavailable" });
    expect(agentCalls.length).toBe(callsBefore);
  });

  it("waits for an in-flight run's final write before the drain resolves", async () => {
    const task = `lifecycle-drain-${randomUUID()}`;
    let release!: () => void;
    behaviour = () =>
      new Promise((resolve) => {
        release = () => resolve(okRun);
      });

    const pending = run(task);
    await vi.waitFor(() => expect(tracker.inFlight).toBe(1));
    // The run is inside the agent once `release` exists.
    await vi.waitFor(() => expect(release).toBeTypeOf("function"));

    const drain = tracker.drain(10_000);
    release();
    expect(await drain).toEqual({ abandoned: 0 });

    // The pool is only closed after this, so the row must already be final.
    const body = (await (await pending).json()) as { runId: string };
    expect(await rowFor(body.runId)).toMatchObject({ status: "completed", success: true });
  });

  it("marks a run that outlives the drain deadline failed rather than leaving it 'running'", async () => {
    // Uses its own tracker: the one above is already draining and refuses runs.
    const ownTracker = new RunTracker();
    const task = `lifecycle-abandon-${randomUUID()}`;
    let release!: () => void;
    const own = createAgentServer(
      {
        runAgent: () =>
          new Promise((resolve) => {
            release = () => resolve(okRun);
          }),
        toolNames: () => [],
      },
      ownTracker,
    );
    await new Promise<void>((resolve) => own.listen(0, resolve));
    const url = `http://127.0.0.1:${(own.address() as AddressInfo).port}`;

    const pending = fetch(`${url}/run`, {
      method: "POST",
      headers: { "Content-Type": "application/json", Authorization: `Bearer ${tokenFor(owner)}` },
      body: JSON.stringify({ task }),
    }).catch(() => undefined);
    await vi.waitFor(() => expect(ownTracker.inFlight).toBe(1));
    await vi.waitFor(() => expect(release).toBeTypeOf("function"));

    expect(await ownTracker.drain(50)).toEqual({ abandoned: 1 });

    const db = await getDbAsync();
    const { rows } = await db.query(
      `SELECT status, success, error_msg FROM agent_runs WHERE task = $1`,
      [task],
    );
    expect(rows[0]).toMatchObject({ status: "failed", success: false });
    expect(String((rows[0] as { error_msg: string }).error_msg)).toMatch(/Interrupted/);

    release();
    await pending;
    own.closeAllConnections();
    await new Promise<void>((resolve) => own.close(() => resolve()));
  });

  it("refuses new runs with 503 once the tracker is draining", async () => {
    // The tracker above has been draining since the earlier test.
    const response = await run(`lifecycle-after-drain-${randomUUID()}`);
    expect(response.status).toBe(503);
    expect(await response.json()).toMatchObject({ code: "shutting_down" });
  });
});

/** Poll for the detached insert, so the test does not race the response. */
async function waitForRun(requestId: string): Promise<Record<string, unknown>> {
  const db = await getDbAsync();
  for (let attempt = 0; attempt < 30; attempt++) {
    const { rows } = await db.query(`SELECT * FROM agent_runs WHERE request_id = $1`, [requestId]);
    if (rows.length > 0) return rows[0] as Record<string, unknown>;
    await new Promise((resolve) => setTimeout(resolve, 100));
  }
  throw new Error(`No agent_runs row was ever written for request ${requestId}`);
}
