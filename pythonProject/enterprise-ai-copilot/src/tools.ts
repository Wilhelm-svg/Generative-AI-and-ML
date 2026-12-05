/**
 * Copilot actions.
 *
 * Two tools are exposed. Both are gated on the caller's signed token: the tool
 * must be in `allowedTools` and the call's userId must match the token subject,
 * so a crafted request body cannot act on another user's behalf.
 */

import { createHash } from "node:crypto";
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

/** Per-call context threaded in by the caller; only used to correlate logs. */
export interface ToolContext {
  requestId?: string;
}

/**
 * Domains the email tool may send to, from EMAIL_ALLOWED_DOMAINS (comma
 * separated, matched exactly and case-insensitively; a leading "@" is ignored).
 *
 * Unset or empty means **no** recipient is allowed. The tool is reachable by any
 * user-role token and the recipient is parsed out of free text, so without an
 * allowlist it is an open relay that mails arbitrary addresses from the
 * deployment's verified sender. Denying by default makes the safe state the one
 * nobody has to opt into.
 */
function allowedEmailDomains(env: NodeJS.ProcessEnv = process.env): Set<string> {
  return new Set(
    (env.EMAIL_ALLOWED_DOMAINS ?? "")
      .split(",")
      .map((domain) => domain.trim().replace(/^@/, "").toLowerCase())
      .filter((domain) => domain.length > 0),
  );
}

/**
 * Key that makes a repeat of the same send a no-op at Resend.
 *
 * Resend deduplicates on the `Idempotency-Key` header for 24 hours and returns
 * the original response for a repeat; the key may be up to 256 characters
 * (https://resend.com/docs/dashboard/emails/idempotency-keys). It is derived from
 * the content rather than random so that the retry of a *request* (a client
 * re-sending after a timeout or a 5xx) produces the same key as the original,
 * which a per-attempt UUID would not. The consequence is deliberate: the same user
 * sending the same message to the same address is delivered once per 24 hours.
 */
export function emailIdempotencyKey(
  userId: string,
  to: string,
  subject: string,
  body: string,
): string {
  const digest = createHash("sha256")
    .update(JSON.stringify([userId, to.toLowerCase(), subject, body]))
    .digest("hex");
  return `copilot-email/${digest}`;
}

async function sendEmail(
  params: Record<string, unknown>,
  userId: string,
  context: ToolContext,
): Promise<Omit<ToolResult, "tool">> {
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

  const allowed = allowedEmailDomains();
  if (allowed.size === 0) {
    return {
      success: false,
      code: "email_recipient_not_allowed",
      message:
        "Failed to send email: no recipient domains are allowed " +
        "(EMAIL_ALLOWED_DOMAINS is not configured).",
    };
  }
  const domain = to.slice(to.lastIndexOf("@") + 1).toLowerCase();
  if (!allowed.has(domain)) {
    return {
      success: false,
      code: "email_recipient_not_allowed",
      message: `Failed to send email: recipient domain '${domain}' is not on the allowed list.`,
    };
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

  // One key for every attempt of this send, so a retry cannot deliver twice.
  const idempotencyKey = emailIdempotencyKey(userId, to, subject, body);

  try {
    const id = await withRetry(
      async () => {
        const response = await fetch(RESEND_ENDPOINT, {
          method: "POST",
          headers: {
            Authorization: `Bearer ${apiKey}`,
            "Content-Type": "application/json",
            "Idempotency-Key": idempotencyKey,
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
        // Only a status that says "not accepted, try again". A timeout or a reset
        // gives no status and leaves it unknown whether the email went out; the
        // outcome is reported as unconfirmed and the caller can repeat the
        // request, which the idempotency key makes safe, rather than this loop
        // guessing.
        shouldRetry: (error) => {
          const status = (error as { status?: number }).status;
          return status === 429 || (status !== undefined && status >= 500);
        },
      },
    );

    return { success: true, message: `Email sent to ${to} (id: ${id})` };
  } catch (error) {
    // The provider's body can quote the request, the sender domain or account
    // state. It goes to the log under the request id; the caller gets a fixed
    // message and a code.
    const status = (error as { status?: number }).status;
    console.error(
      `[send_email] ${context.requestId ?? "-"} Resend failed` +
        `${status === undefined ? "" : ` (${status})`}: ${(error as Error).message}`,
    );

    if (status === undefined) {
      return {
        success: false,
        code: "email_delivery_unconfirmed",
        message:
          "Failed to send email: no response from the email provider, so delivery is " +
          "unconfirmed. Repeating the same request will not send a second copy.",
      };
    }
    if (status === 429 || status >= 500) {
      return {
        success: false,
        code: "email_provider_unavailable",
        message: "Failed to send email: the email provider is unavailable. Try again later.",
      };
    }
    return {
      success: false,
      code: "email_provider_rejected",
      message: "Failed to send email: the email provider rejected the request.",
    };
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
  context: ToolContext = {},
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
      return { tool: call.tool, ...(await sendEmail(call.params, call.userId, context)) };
    case "write_db_record":
      return { tool: call.tool, ...(await writeDbRecord(call.params, call.userId)) };
  }
}
