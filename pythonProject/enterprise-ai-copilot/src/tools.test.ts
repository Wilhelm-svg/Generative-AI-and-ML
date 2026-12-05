import { afterAll, afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import { emailIdempotencyKey, executeToolCall, type UserPermissions } from "./tools.js";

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

  beforeEach(() => {
    // The tool refuses every recipient until a domain is allowed; the tests below
    // are about what happens after that gate, which has its own describe.
    process.env.EMAIL_ALLOWED_DOMAINS = "example.com";
  });

  afterEach(() => {
    globalThis.fetch = originalFetch;
    delete process.env.RESEND_API_KEY;
    delete process.env.EMAIL_FROM;
    delete process.env.EMAIL_ALLOWED_DOMAINS;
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
    expect(result.message).toMatch(/rejected the request/);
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

describe("send_email recipient allowlist", () => {
  const originalFetch = globalThis.fetch;
  const call = (to: string): Promise<{ success: boolean; message: string; code?: string }> =>
    executeToolCall(
      { tool: "send_email", params: { to, body: "hi" }, userId: "alice" },
      fullAccess,
    );

  const stubOk = (): ReturnType<typeof vi.fn> => {
    const fetchMock = vi
      .fn()
      .mockImplementation(() =>
        Promise.resolve(new Response(JSON.stringify({ id: "msg_ok" }), { status: 200 })),
      );
    globalThis.fetch = fetchMock as unknown as typeof fetch;
    return fetchMock;
  };

  beforeEach(() => {
    process.env.RESEND_API_KEY = "re_test";
  });

  afterEach(() => {
    globalThis.fetch = originalFetch;
    delete process.env.RESEND_API_KEY;
    delete process.env.EMAIL_ALLOWED_DOMAINS;
  });

  it("sends to nobody when no allowlist is configured", async () => {
    // Any user-role token can reach this tool and the recipient is read out of
    // free text, so an unset list must mean "deny", not "anyone".
    delete process.env.EMAIL_ALLOWED_DOMAINS;
    const fetchMock = stubOk();

    const result = await call("ops@example.com");

    expect(result.success).toBe(false);
    expect(result.code).toBe("email_recipient_not_allowed");
    expect(result.message).toMatch(/EMAIL_ALLOWED_DOMAINS is not configured/);
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it("treats a blank allowlist as unset", async () => {
    process.env.EMAIL_ALLOWED_DOMAINS = " , ,";
    const fetchMock = stubOk();

    expect((await call("ops@example.com")).success).toBe(false);
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it("refuses a domain that is not listed, including look-alikes and subdomains", async () => {
    process.env.EMAIL_ALLOWED_DOMAINS = "example.com";
    const fetchMock = stubOk();

    for (const to of [
      "victim@gmail.com",
      "ops@example.com.evil.net",
      "ops@mail.example.com",
      "ops@notexample.com",
    ]) {
      const result = await call(to);
      expect(result.success, to).toBe(false);
      expect(result.code).toBe("email_recipient_not_allowed");
    }
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it("allows a listed domain regardless of case, spacing or a leading @", async () => {
    process.env.EMAIL_ALLOWED_DOMAINS = " @Example.com , corp.example.org ";
    const fetchMock = stubOk();

    expect((await call("Ops@EXAMPLE.COM")).success).toBe(true);
    expect((await call("lead@corp.example.org")).success).toBe(true);
    expect(fetchMock).toHaveBeenCalledTimes(2);
  });
});

describe("send_email idempotency and retry policy", () => {
  const originalFetch = globalThis.fetch;
  const headersOf = (fetchMock: ReturnType<typeof vi.fn>, index: number): Record<string, string> =>
    (fetchMock.mock.calls[index] as [string, RequestInit])[1].headers as Record<string, string>;

  const send = (
    params: Record<string, unknown> = {},
    userId = "alice",
    requestId?: string,
  ): Promise<{ success: boolean; message: string; code?: string }> =>
    executeToolCall(
      {
        tool: "send_email",
        params: { to: "ops@example.com", subject: "Outage", body: "All clear", ...params },
        userId,
      },
      { userId, allowedTools: ["send_email"] },
      { requestId },
    );

  beforeEach(() => {
    process.env.RESEND_API_KEY = "re_test";
    process.env.EMAIL_ALLOWED_DOMAINS = "example.com";
  });

  afterEach(() => {
    globalThis.fetch = originalFetch;
    delete process.env.RESEND_API_KEY;
    delete process.env.EMAIL_ALLOWED_DOMAINS;
    vi.restoreAllMocks();
  });

  it("sends an Idempotency-Key that is identical for a repeat of the same request", async () => {
    // Resend dedupes on this header for 24 hours, so a client that retries after
    // a timeout or a 5xx cannot cause a second delivery.
    const fetchMock = vi
      .fn()
      .mockImplementation(() =>
        Promise.resolve(new Response(JSON.stringify({ id: "m" }), { status: 200 })),
      );
    globalThis.fetch = fetchMock as unknown as typeof fetch;

    await send();
    await send();

    const first = headersOf(fetchMock, 0)["Idempotency-Key"];
    expect(first).toMatch(/^copilot-email\/[0-9a-f]{64}$/);
    // Resend accepts 1 to 256 characters.
    expect(first.length).toBeLessThanOrEqual(256);
    expect(headersOf(fetchMock, 1)["Idempotency-Key"]).toBe(first);
  });

  it("derives a different key when the sender, recipient, subject or body differ", async () => {
    // Otherwise two genuinely different emails would be collapsed into one, and
    // Resend answers a reused key with a different payload by returning 409.
    const base = emailIdempotencyKey("alice", "ops@example.com", "Outage", "All clear");
    expect(emailIdempotencyKey("bob", "ops@example.com", "Outage", "All clear")).not.toBe(base);
    expect(emailIdempotencyKey("alice", "other@example.com", "Outage", "All clear")).not.toBe(base);
    expect(emailIdempotencyKey("alice", "ops@example.com", "Other", "All clear")).not.toBe(base);
    expect(emailIdempotencyKey("alice", "ops@example.com", "Outage", "Different")).not.toBe(base);
    // Address case is not a different recipient.
    expect(emailIdempotencyKey("alice", "OPS@example.com", "Outage", "All clear")).toBe(base);
    // Field boundaries are part of the key: ("ab","c") is not ("a","bc").
    expect(emailIdempotencyKey("alice", "ops@example.com", "ab", "c")).not.toBe(
      emailIdempotencyKey("alice", "ops@example.com", "a", "bc"),
    );
  });

  it("reuses one key across the retries of a 5xx, then succeeds", async () => {
    let call = 0;
    const fetchMock = vi
      .fn()
      .mockImplementation(() =>
        Promise.resolve(
          ++call === 1
            ? new Response("upstream down", { status: 503 })
            : new Response(JSON.stringify({ id: "msg_retry" }), { status: 200 }),
        ),
      );
    globalThis.fetch = fetchMock as unknown as typeof fetch;
    vi.spyOn(console, "error").mockImplementation(() => undefined);

    const result = await send();

    expect(result.success).toBe(true);
    expect(fetchMock).toHaveBeenCalledTimes(2);
    expect(headersOf(fetchMock, 1)["Idempotency-Key"]).toBe(
      headersOf(fetchMock, 0)["Idempotency-Key"],
    );
  });

  it("retries a rate limit, and gives up with a fixed message after three attempts", async () => {
    const fetchMock = vi
      .fn()
      .mockImplementation(() =>
        Promise.resolve(new Response("account quota detail for acme", { status: 429 })),
      );
    globalThis.fetch = fetchMock as unknown as typeof fetch;
    const consoleError = vi.spyOn(console, "error").mockImplementation(() => undefined);

    const result = await send({}, "alice", "req-429");

    expect(fetchMock).toHaveBeenCalledTimes(3);
    expect(result).toMatchObject({ success: false, code: "email_provider_unavailable" });
    // The provider's body stays in the log, joined to the request by its id.
    expect(result.message).not.toMatch(/acme|quota/);
    const logged = consoleError.mock.calls.map((entry) => String(entry[0])).join("\n");
    expect(logged).toContain("req-429");
    expect(logged).toContain("account quota detail for acme");
  });

  it("does not retry a client error, and does not echo the provider's body", async () => {
    const fetchMock = vi
      .fn()
      .mockImplementation(() =>
        Promise.resolve(new Response("domain acme.test is not verified", { status: 422 })),
      );
    globalThis.fetch = fetchMock as unknown as typeof fetch;
    vi.spyOn(console, "error").mockImplementation(() => undefined);

    const result = await send();

    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(result).toMatchObject({ success: false, code: "email_provider_rejected" });
    expect(result.message).not.toMatch(/acme|verified/);
  });

  it("does not retry a timeout, and reports the delivery as unconfirmed", async () => {
    // A timeout does not say whether the email went out. Resending blind is how
    // duplicates happen; the caller is told, and a repeat is safe because of the key.
    const fetchMock = vi
      .fn()
      .mockRejectedValue(new DOMException("The operation was aborted", "TimeoutError"));
    globalThis.fetch = fetchMock as unknown as typeof fetch;
    vi.spyOn(console, "error").mockImplementation(() => undefined);

    const result = await send();

    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(result).toMatchObject({ success: false, code: "email_delivery_unconfirmed" });
    expect(result.message).toMatch(/will not send a second copy/);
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
