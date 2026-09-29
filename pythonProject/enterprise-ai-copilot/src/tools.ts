/**
 * Copilot actions.
 *
 * Two tools are exposed. Both are gated on the caller's signed token: the tool
 * must be in `allowedTools` and the call's userId must match the token subject,
 * so a crafted request body cannot act on another user's behalf.
 */

import { withRetry } from "../../shared/llmops.js";
import { TOOL_NAMES, type ToolCall, type ToolName, type ToolResult } from "./types.js";

const RESEND_ENDPOINT = "https://api.resend.com/emails";
const REQUEST_TIMEOUT_MS = 15_000;

/**
 * Default record file for the no-database fallback. Kept under data/ (which is
 * gitignored) so local runs and test fuzzing never dirty the working tree.
 */
const DEFAULT_RECORD_FILE = "data/records.json";

export interface UserPermissions {
  userId: string;
  allowedTools: string[];
}

export function isToolName(value: unknown): value is ToolName {
  return typeof value === "string" && (TOOL_NAMES as readonly string[]).includes(value);
}

// ── send_email ────────────────────────────────────────────────────────────

const EMAIL_PATTERN = /^[^\s@]+@[^\s@]+\.[^\s@]{2,}$/;

async function sendEmail(params: Record<string, unknown>): Promise<Omit<ToolResult, "tool">> {
  const to = typeof params.to === "string" ? params.to.trim() : "";
  const subject =
    typeof params.subject === "string" && params.subject.trim().length > 0
      ? params.subject.trim()
      : "Message from AI Copilot";
  const body =
    (typeof params.body === "string" && params.body) ||
    (typeof params.message === "string" && params.message) ||
    "";

  if (!EMAIL_PATTERN.test(to)) {
    return { success: false, message: `Invalid recipient address: ${to || "(missing)"}` };
  }
  if (body.trim().length === 0) {
    return { success: false, message: "Refusing to send an email with an empty body" };
  }

  const apiKey = process.env.RESEND_API_KEY;
  if (!apiKey) {
    return {
      success: false,
      message: "RESEND_API_KEY is not configured — the email tool is disabled.",
    };
  }

  // Resend requires a verified sender; onboarding@resend.dev works for testing.
  // An empty value is treated as unset, since compose passes through "" for
  // variables absent from .env.
  const from = process.env.EMAIL_FROM?.trim() || "AI Copilot <onboarding@resend.dev>";

  try {
    const id = await withRetry(
      async () => {
        const response = await fetch(RESEND_ENDPOINT, {
          method: "POST",
          headers: {
            Authorization: `Bearer ${apiKey}`,
            "Content-Type": "application/json",
          },
          body: JSON.stringify({ from, to: [to], subject, text: body }),
          signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS),
        });

        if (!response.ok) {
          const detail = await response.text().catch(() => "");
          const error = new Error(
            `Resend responded ${response.status}: ${detail.slice(0, 200)}`,
          ) as Error & { status: number };
          error.status = response.status;
          throw error;
        }

        const payload = (await response.json()) as { id?: string };
        return payload.id ?? "unknown";
      },
      {
        label: "resend-email",
        maxAttempts: 3,
        shouldRetry: (error) => {
          const status = (error as { status?: number }).status;
          return status === undefined || status === 429 || status >= 500;
        },
      },
    );

    return { success: true, message: `Email sent to ${to} (id: ${id})` };
  } catch (error) {
    return { success: false, message: `Failed to send email: ${(error as Error).message}` };
  }
}

// ── write_db_record ───────────────────────────────────────────────────────

/**
 * Serialises file writes. Concurrent read-modify-write on a single JSON file
 * loses records, and the property tests exercise exactly that concurrency.
 */
let fileWriteQueue: Promise<unknown> = Promise.resolve();

function enqueueFileWrite<T>(operation: () => Promise<T>): Promise<T> {
  const result = fileWriteQueue.then(operation, operation);
  fileWriteQueue = result.catch(() => undefined);
  return result;
}

async function appendToRecordFile(record: unknown): Promise<number> {
  const { readFile, writeFile, mkdir, rename } = await import("node:fs/promises");
  const path = await import("node:path");

  const filePath = path.resolve(process.env.COPILOT_RECORD_FILE ?? DEFAULT_RECORD_FILE);

  return enqueueFileWrite(async () => {
    await mkdir(path.dirname(filePath), { recursive: true });

    let records: unknown[] = [];
    try {
      const existing = await readFile(filePath, "utf-8");
      const parsed: unknown = JSON.parse(existing);
      if (Array.isArray(parsed)) records = parsed;
    } catch {
      // Missing or corrupt file: start a fresh array rather than failing the call.
    }

    records.push(record);

    // Write to a temporary file and rename, so an interrupted write cannot
    // leave truncated JSON behind.
    const tempPath = `${filePath}.tmp`;
    await writeFile(tempPath, JSON.stringify(records, null, 2), "utf-8");
    await rename(tempPath, filePath);

    return records.length;
  });
}

async function writeDbRecord(
  params: Record<string, unknown>,
  userId: string,
): Promise<Omit<ToolResult, "tool">> {
  const record = { ...params, userId, timestamp: new Date().toISOString() };

  if (process.env.DATABASE_URL) {
    try {
      const { getDbAsync } = await import("../../shared/db.js");
      const db = await getDbAsync();
      const result = await db.query(
        `INSERT INTO copilot_records (user_id, data) VALUES ($1, $2::jsonb) RETURNING id`,
        [userId, JSON.stringify(record)],
      );
      const [inserted] = result.rows as { id: string | number }[];
      return {
        success: true,
        message: `Record ${String(inserted.id)} written to PostgreSQL`,
      };
    } catch (error) {
      console.warn(
        `[write_db_record] PostgreSQL unavailable, falling back to file storage: ${(error as Error).message}`,
      );
    }
  }

  try {
    const total = await appendToRecordFile(record);
    return { success: true, message: `Record written to local JSON store (${total} total)` };
  } catch (error) {
    return { success: false, message: `Failed to persist record: ${(error as Error).message}` };
  }
}

// ── Dispatch ──────────────────────────────────────────────────────────────

export async function executeToolCall(
  call: ToolCall,
  permissions: UserPermissions,
): Promise<ToolResult> {
  if (call.userId !== permissions.userId) {
    return {
      tool: call.tool,
      success: false,
      message: "Permission denied: the tool call does not belong to the authenticated user",
    };
  }

  if (!isToolName(call.tool)) {
    return { tool: call.tool, success: false, message: `Unknown tool "${String(call.tool)}"` };
  }

  if (!permissions.allowedTools.includes(call.tool)) {
    return {
      tool: call.tool,
      success: false,
      message: `Permission denied: your role may not use the "${call.tool}" tool`,
    };
  }

  switch (call.tool) {
    case "send_email":
      return { tool: call.tool, ...(await sendEmail(call.params)) };
    case "write_db_record":
      return { tool: call.tool, ...(await writeDbRecord(call.params, call.userId)) };
  }
}
