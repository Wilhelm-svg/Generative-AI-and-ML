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

import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { randomUUID } from "node:crypto";
import type { AddressInfo } from "node:net";
import type { Server } from "node:http";
import { closeDb, getDbAsync, initDb } from "../../../shared/db.js";
import { logRequest } from "../../../shared/observability.js";
import { generateToken } from "../../src/auth.js";
import { createAgentServer } from "../../src/server.js";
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

    // Persistence is detached from the response, so poll briefly for the row.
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
