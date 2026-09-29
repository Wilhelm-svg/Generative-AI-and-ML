import { afterAll, afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import { executeToolCall, type UserPermissions } from "./tools.js";

const fullAccess: UserPermissions = {
  userId: "alice",
  allowedTools: ["send_email", "write_db_record"],
};

let workDir: string;

beforeEach(async () => {
  // Each test writes into a fresh temp directory so the suite never leaves
  // records behind in the repository.
  workDir = await mkdtemp(path.join(tmpdir(), "copilot-tools-"));
  process.env.COPILOT_RECORD_FILE = path.join(workDir, "records.json");
  delete process.env.DATABASE_URL;
});

afterAll(async () => {
  if (workDir) await rm(workDir, { recursive: true, force: true });
});

describe("executeToolCall authorisation", () => {
  it("denies a tool the caller's role does not grant", async () => {
    const readonly: UserPermissions = { userId: "alice", allowedTools: [] };
    const result = await executeToolCall(
      { tool: "write_db_record", params: { content: "x" }, userId: "alice" },
      readonly,
    );

    expect(result.success).toBe(false);
    expect(result.message).toMatch(/permission denied/i);
  });

  it("denies a call whose userId does not match the authenticated subject", async () => {
    // Guards against a request body naming another user than the token does.
    const result = await executeToolCall(
      { tool: "write_db_record", params: { content: "x" }, userId: "mallory" },
      fullAccess,
    );

    expect(result.success).toBe(false);
    expect(result.message).toMatch(/does not belong to the authenticated user/i);
  });
});

describe("tool behaviour", () => {
  it("write_db_record appends to the configured JSON store", async () => {
    const first = await executeToolCall(
      { tool: "write_db_record", params: { content: "first" }, userId: "alice" },
      fullAccess,
    );
    const second = await executeToolCall(
      { tool: "write_db_record", params: { content: "second" }, userId: "alice" },
      fullAccess,
    );

    expect(first.success).toBe(true);
    expect(second.success).toBe(true);

    const stored = JSON.parse(await readFile(process.env.COPILOT_RECORD_FILE as string, "utf-8"));
    expect(stored).toHaveLength(2);
    expect(stored[0]).toMatchObject({ content: "first", userId: "alice" });
    expect(stored[1]).toMatchObject({ content: "second", userId: "alice" });
  });

  it("send_email validates the recipient before calling the provider", async () => {
    const result = await executeToolCall(
      { tool: "send_email", params: { to: "not-an-address", body: "hi" }, userId: "alice" },
      fullAccess,
    );

    expect(result.success).toBe(false);
    expect(result.message).toMatch(/invalid recipient/i);
  });
});

describe("send_email against a stubbed Resend", () => {
  const originalFetch = globalThis.fetch;

  afterEach(() => {
    globalThis.fetch = originalFetch;
    delete process.env.RESEND_API_KEY;
    delete process.env.EMAIL_FROM;
  });

  const call = (params: Record<string, unknown>): Promise<{ success: boolean; message: string }> =>
    executeToolCall({ tool: "send_email", params, userId: "alice" }, fullAccess);

  it("reports the tool as disabled when no API key is configured", async () => {
    // A misconfigured integration must say so rather than appear to have sent mail.
    const fetchMock = vi.fn();
    globalThis.fetch = fetchMock as unknown as typeof fetch;

    const result = await call({ to: "ops@example.com", body: "hello" });

    expect(result.success).toBe(false);
    expect(result.message).toMatch(/RESEND_API_KEY/);
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it("refuses an empty body before calling the provider", async () => {
    process.env.RESEND_API_KEY = "re_test";
    const fetchMock = vi.fn();
    globalThis.fetch = fetchMock as unknown as typeof fetch;

    const result = await call({ to: "ops@example.com", body: "   " });

    expect(result.success).toBe(false);
    expect(result.message).toMatch(/empty body/i);
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it("sends the message and returns the provider's id", async () => {
    process.env.RESEND_API_KEY = "re_test";
    const fetchMock = vi.fn().mockResolvedValue(
      new Response(JSON.stringify({ id: "msg_123" }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      }),
    );
    globalThis.fetch = fetchMock as unknown as typeof fetch;

    const result = await call({ to: "ops@example.com", subject: "Outage", body: "All clear" });

    expect(result.success).toBe(true);
    expect(result.message).toContain("msg_123");

    const [url, init] = fetchMock.mock.calls[0] as [string, RequestInit];
    expect(url).toBe("https://api.resend.com/emails");
    expect((init.headers as Record<string, string>).Authorization).toBe("Bearer re_test");
    expect(JSON.parse(String(init.body))).toMatchObject({
      to: ["ops@example.com"],
      subject: "Outage",
      text: "All clear",
    });
  });

  it("treats a blank EMAIL_FROM as unset", async () => {
    // docker compose passes through "" for variables absent from .env, and an
    // empty From is rejected by the provider.
    process.env.RESEND_API_KEY = "re_test";
    process.env.EMAIL_FROM = "   ";
    globalThis.fetch = vi
      .fn()
      .mockResolvedValue(
        new Response(JSON.stringify({ id: "msg_1" }), { status: 200 }),
      ) as unknown as typeof fetch;

    await call({ to: "ops@example.com", body: "hi" });

    const [, init] = (globalThis.fetch as unknown as { mock: { calls: [string, RequestInit][] } })
      .mock.calls[0];
    expect(JSON.parse(String(init.body)).from).toMatch(/@/);
  });

  it("accepts `message` as an alias for the body", async () => {
    process.env.RESEND_API_KEY = "re_test";
    globalThis.fetch = vi
      .fn()
      .mockResolvedValue(
        new Response(JSON.stringify({ id: "msg_2" }), { status: 200 }),
      ) as unknown as typeof fetch;

    const result = await call({ to: "ops@example.com", message: "via alias" });

    expect(result.success).toBe(true);
    const [, init] = (globalThis.fetch as unknown as { mock: { calls: [string, RequestInit][] } })
      .mock.calls[0];
    expect(JSON.parse(String(init.body)).text).toBe("via alias");
  });

  it("surfaces a provider rejection as a failed result rather than throwing", async () => {
    // The orchestrator turns this into a chat reply, so a throw here would become
    // a 500 for what is really a reportable tool outcome.
    process.env.RESEND_API_KEY = "re_test";
    globalThis.fetch = vi
      .fn()
      .mockResolvedValue(
        new Response("domain not verified", { status: 403 }),
      ) as unknown as typeof fetch;

    const result = await call({ to: "ops@example.com", body: "hi" });

    expect(result.success).toBe(false);
    expect(result.message).toMatch(/403/);
  });

  it("rejects a recipient that is not an address, without a network call", async () => {
    process.env.RESEND_API_KEY = "re_test";
    const fetchMock = vi.fn();
    globalThis.fetch = fetchMock as unknown as typeof fetch;

    for (const to of ["", "   ", "nope", "a@b", "a b@example.com"]) {
      const result = await call({ to, body: "hi" });
      expect(result.success).toBe(false);
    }
    expect(fetchMock).not.toHaveBeenCalled();
  });
});

describe("write_db_record dispatch", () => {
  it("rejects an unknown tool name", async () => {
    const result = await executeToolCall(
      { tool: "drop_tables" as unknown as "send_email", params: {}, userId: "alice" },
      { userId: "alice", allowedTools: ["drop_tables"] },
    );

    expect(result.success).toBe(false);
    expect(result.message).toMatch(/unknown tool/i);
  });

  it("stamps the record with the authenticated user and a timestamp", async () => {
    await executeToolCall(
      { tool: "write_db_record", params: { note: "audit" }, userId: "alice" },
      fullAccess,
    );

    const stored = JSON.parse(
      await readFile(process.env.COPILOT_RECORD_FILE as string, "utf-8"),
    ) as { note: string; userId: string; timestamp: string }[];

    expect(stored[0].userId).toBe("alice");
    expect(Number.isNaN(Date.parse(stored[0].timestamp))).toBe(false);
  });

  it("does not lose records when writes overlap", async () => {
    // A single JSON file is a read-modify-write, so concurrent tool calls would
    // otherwise drop entries.
    await Promise.all(
      Array.from({ length: 12 }, (_, i) =>
        executeToolCall(
          { tool: "write_db_record", params: { index: i }, userId: "alice" },
          fullAccess,
        ),
      ),
    );

    const stored = JSON.parse(
      await readFile(process.env.COPILOT_RECORD_FILE as string, "utf-8"),
    ) as { index: number }[];

    expect(stored).toHaveLength(12);
    expect([...stored.map((entry) => entry.index)].sort((a, b) => a - b)).toEqual([
      0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11,
    ]);
  });

  it("recovers from a corrupt record file instead of failing the call", async () => {
    await writeFile(process.env.COPILOT_RECORD_FILE as string, "{ not json", "utf-8");

    const result = await executeToolCall(
      { tool: "write_db_record", params: { note: "after corruption" }, userId: "alice" },
      fullAccess,
    );

    expect(result.success).toBe(true);
    const stored = JSON.parse(
      await readFile(process.env.COPILOT_RECORD_FILE as string, "utf-8"),
    ) as unknown[];
    expect(stored).toHaveLength(1);
  });
});

/**
 * write_db_record against Postgres.
 *
 * The tool prefers the database and silently degrades to a local JSON file when
 * it is unreachable. That fallback is the whole point of the design — a tool call
 * must not fail because the durable store is down — but until now only the file
 * branch was tested, so neither the Postgres path nor the switch between them had
 * ever run.
 */
describe("write_db_record against Postgres", () => {
  const dbQuery = vi.fn();

  beforeEach(() => {
    dbQuery.mockReset();
    process.env.DATABASE_URL = "postgresql://ai:secret@localhost:5432/ai_platform";
    vi.doMock("../../shared/db.js", () => ({
      getDbAsync: () => Promise.resolve({ query: (...args: unknown[]) => dbQuery(...args) }),
    }));
  });

  afterEach(() => {
    vi.doUnmock("../../shared/db.js");
    vi.resetModules();
    delete process.env.DATABASE_URL;
  });

  /** Re-imported per test so the per-test `doMock` applies. */
  const callTool = async (): Promise<{ success: boolean; message: string }> => {
    const { executeToolCall: execute } = await import("./tools.js");
    return execute({ tool: "write_db_record", params: { note: "n" }, userId: "alice" }, fullAccess);
  };

  it("writes to Postgres and reports the generated id", async () => {
    dbQuery.mockResolvedValue({ rows: [{ id: 42 }] });

    const result = await callTool();

    expect(result.success).toBe(true);
    expect(result.message).toMatch(/Record 42 written to PostgreSQL/);

    const [sql, params] = dbQuery.mock.calls[0] as [string, [string, string]];
    // Parameterised, and the payload is bound as jsonb rather than concatenated.
    expect(sql).toMatch(/INSERT INTO copilot_records/);
    expect(sql).toMatch(/\$2::jsonb/);
    expect(params[0]).toBe("alice");
    // The stored row carries the authenticated subject, not just the params.
    expect(JSON.parse(params[1])).toMatchObject({ note: "n", userId: "alice" });
  });

  it("falls back to the file store when the database rejects, and says so once", async () => {
    // A tool call is a user-visible action. Failing it because the audit store is
    // down would be a worse outcome than recording it locally and warning.
    const consoleWarn = vi.spyOn(console, "warn").mockImplementation(() => undefined);
    dbQuery.mockRejectedValue(new Error("ECONNREFUSED 127.0.0.1:5432"));

    try {
      const result = await callTool();

      expect(result.success).toBe(true);
      expect(result.message).toMatch(/local JSON store/);
      expect(consoleWarn).toHaveBeenCalledTimes(1);
      expect(consoleWarn.mock.calls[0][0]).toMatch(/PostgreSQL unavailable/);
      // The record really did land somewhere durable-ish, not just in a message.
      const stored = JSON.parse(
        await readFile(process.env.COPILOT_RECORD_FILE as string, "utf-8"),
      ) as { note: string }[];
      expect(stored).toHaveLength(1);
      expect(stored[0]).toMatchObject({ note: "n", userId: "alice" });
    } finally {
      consoleWarn.mockRestore();
    }
  });

  it("reports a failure when neither the database nor the file store can be written", async () => {
    // Both backends gone is the one case where the tool must admit failure rather
    // than claim success, because nothing was persisted anywhere.
    const consoleWarn = vi.spyOn(console, "warn").mockImplementation(() => undefined);
    dbQuery.mockRejectedValue(new Error("ECONNREFUSED"));

    // A regular file where a directory is expected: mkdir fails with ENOTDIR,
    // which is what a misconfigured COPILOT_RECORD_FILE actually looks like.
    const blocker = path.join(workDir, "not-a-directory");
    await writeFile(blocker, "", "utf-8");
    process.env.COPILOT_RECORD_FILE = path.join(blocker, "records.json");

    try {
      const result = await callTool();

      expect(result.success).toBe(false);
      expect(result.message).toMatch(/Failed to persist record/);
    } finally {
      consoleWarn.mockRestore();
    }
  });

  it("skips Postgres entirely when DATABASE_URL is unset", async () => {
    delete process.env.DATABASE_URL;

    const result = await callTool();

    expect(result.success).toBe(true);
    expect(result.message).toMatch(/local JSON store/);
    expect(dbQuery).not.toHaveBeenCalled();
  });
});
