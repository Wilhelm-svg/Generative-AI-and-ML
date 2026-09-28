import { afterAll, beforeEach, describe, expect, it } from "vitest";
import { mkdtemp, readFile, rm } from "node:fs/promises";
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
