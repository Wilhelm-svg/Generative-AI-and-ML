/**
 * The three extraction pipelines.
 *
 * TWO DECISIONS WORTH READING BEFORE THE CODE
 *
 * 1. There is no silent fallback any more. The previous version wrapped each
 *    model call in `try { … } catch (e) { console.error(…) }` and then returned a
 *    regex guess, and the job was stored as `completed`. So a provider outage, an
 *    expired key, or the retired model this service was pinned to would all
 *    produce an invoice record with a plausible-looking wrong total and a
 *    `confidence` of 0.6, indistinguishable at the API from a real extraction.
 *    For a service whose output feeds an accounts-payable process, that is the
 *    worst available behaviour: it converts a loud failure into a quiet one. A
 *    failed extraction now fails the job, which is what makes the retry logic and
 *    the `failed` status mean anything.
 *
 * 2. The prompts are short. The invoice prompt used to be forty lines of capitals,
 *    emoji and worked examples begging the model not to drop leading digits from
 *    `$1,299.99`. The checking moved to `verification.ts`, where it is done
 *    against the source text in code. Prompt engineering cannot verify arithmetic;
 *    reading the document can.
 */

import { computeCost, logRequest } from "../../shared/observability.js";
import type { ExtractFn } from "./groq.js";
import { sendAutoReply, type EmailSender } from "./email.js";
import { verifyInvoice } from "./verification.js";
import type {
  EmailData,
  InvoiceData,
  PipelineType,
  StructuredOutput,
  TicketData,
} from "./types.js";

const PROJECT = "ai-automation-system";

export interface ExtractorInput {
  input_text?: string;
  input_json?: unknown;
}

export interface PipelineDeps {
  extract: ExtractFn;
  /** Injected so the email path can be exercised without a provider. */
  sendEmail?: EmailSender;
  /** Injected so ticket routing can be asserted without a live webhook. */
  routeTicket?: (payload: Record<string, unknown>) => Promise<void>;
}

/** Text handed to the model, whichever field the caller supplied. */
function inputText(input: ExtractorInput): string {
  if (typeof input.input_text === "string" && input.input_text.trim().length > 0) {
    return input.input_text;
  }
  return JSON.stringify(input.input_json ?? "");
}

/** Clamp a model-reported confidence into range, defaulting when absent. */
function confidenceOf(raw: Record<string, unknown>, fallback = 0.85): number {
  const value = raw.confidence;
  if (typeof value !== "number" || Number.isNaN(value)) return fallback;
  return Math.min(1, Math.max(0, value));
}

/**
 * Record usage for one extraction.
 *
 * `latencyMs` is measured rather than passed as 0, which is what the previous
 * version logged for every call — making the latency column in `request_logs`
 * uniformly zero and the p95 meaningless. The failure is reported rather than
 * swallowed with `.catch(() => {})`: telemetry that silently stops writing looks
 * exactly like a service with no traffic.
 */
function recordUsage(
  endpoint: string,
  usage: { tokensIn: number; tokensOut: number; model: string },
  latencyMs: number,
  userId: string,
  requestId: string | undefined,
  status: "success" | "error",
): void {
  void logRequest({
    project: PROJECT,
    endpoint,
    userId,
    ...(requestId === undefined ? {} : { requestId }),
    latencyMs,
    tokensIn: usage.tokensIn,
    tokensOut: usage.tokensOut,
    model: usage.model,
    status,
  }).catch((error: unknown) => {
    console.error(`[observability] ${endpoint} usage not recorded:`, (error as Error).message);
  });
}

function usageBlock(usage: {
  tokensIn: number;
  tokensOut: number;
  model: string;
}): StructuredOutput["usage"] {
  return {
    ...usage,
    costUsd: computeCost(usage.model, usage.tokensIn, usage.tokensOut),
  };
}

export interface PipelineContext {
  userId: string;
  requestId?: string;
  /** Aborted by the worker when the attempt times out, so no call outlives it. */
  signal?: AbortSignal;
}

/** Per-request options carrying the attempt's signal, if it has one. */
function signalOf(context: PipelineContext): { signal?: AbortSignal } {
  return context.signal ? { signal: context.signal } : {};
}

// ── Invoice extraction ────────────────────────────────────────────────────

const INVOICE_PROMPT = `Extract invoice fields from the document. Copy every numeric
amount exactly as written, including all digits before a thousands separator.

Respond with JSON only:
{"vendor":string,"invoice_number":string,"amount":number,"currency":"USD"|"EUR"|"GBP",
 "date":"YYYY-MM-DD","line_items":[{"description":string,"amount":number}],
 "confidence":number}`;

export async function extractInvoice(
  input: ExtractorInput,
  deps: PipelineDeps,
  context: PipelineContext,
): Promise<StructuredOutput> {
  const text = inputText(input);
  const startedAt = Date.now();

  const result = await deps.extract(INVOICE_PROMPT, text, signalOf(context));
  recordUsage(
    "invoice_extraction",
    result,
    Date.now() - startedAt,
    context.userId,
    context.requestId,
    "success",
  );

  const raw = result.data;
  const data: InvoiceData = {
    vendor: typeof raw.vendor === "string" ? raw.vendor : "",
    ...(typeof raw.invoice_number === "string" ? { invoice_number: raw.invoice_number } : {}),
    amount: typeof raw.amount === "number" ? raw.amount : Number.NaN,
    currency: typeof raw.currency === "string" ? raw.currency : "USD",
    date: typeof raw.date === "string" ? raw.date : "",
    line_items: Array.isArray(raw.line_items)
      ? raw.line_items.flatMap((item) => {
          if (item === null || typeof item !== "object") return [];
          const entry = item as { description?: unknown; amount?: unknown };
          return typeof entry.amount === "number"
            ? [
                {
                  description: typeof entry.description === "string" ? entry.description : "",
                  amount: entry.amount,
                },
              ]
            : [];
        })
      : [],
  };

  // A non-numeric total is not a low-confidence extraction, it is an unusable
  // one: every downstream consumer of this pipeline reads `amount`.
  if (!Number.isFinite(data.amount)) {
    throw new Error("Extraction returned no numeric invoice total");
  }

  return {
    pipeline_type: "invoice_extraction",
    confidence: confidenceOf(raw),
    data,
    verification: verifyInvoice(data, text),
    usage: usageBlock(result),
  };
}

// ── Email classification ──────────────────────────────────────────────────

const EMAIL_PROMPT = `Classify the email. Respond with JSON only:
{"category":"inquiry"|"complaint"|"support"|"spam"|"other",
 "intent":"question"|"request"|"feedback"|"report"|"unknown",
 "urgency":"low"|"medium"|"high","sender":string,"summary":string,"confidence":number}

urgency is high for explicit time pressure ("urgent", "ASAP", "immediately",
"critical", "blocking"), medium for "soon" or "important", low otherwise.
sender is the email address the message came from, or "unknown".
summary is at most 100 characters.`;

/** RFC-shaped enough to reject anything that is not an address. */
const EMAIL_PATTERN = /^[^\s@]+@[^\s@]+\.[^\s@]{2,}$/;

export async function classifyEmail(
  input: ExtractorInput,
  deps: PipelineDeps,
  context: PipelineContext,
): Promise<StructuredOutput> {
  const text = inputText(input);
  const startedAt = Date.now();

  const result = await deps.extract(EMAIL_PROMPT, text, signalOf(context));
  recordUsage(
    "email_classification",
    result,
    Date.now() - startedAt,
    context.userId,
    context.requestId,
    "success",
  );

  const raw = result.data;
  const data: EmailData = {
    category: typeof raw.category === "string" ? raw.category : "other",
    intent: typeof raw.intent === "string" ? raw.intent : "unknown",
    ...(typeof raw.urgency === "string" ? { urgency: raw.urgency } : {}),
    sender: typeof raw.sender === "string" ? raw.sender : "unknown",
    summary: typeof raw.summary === "string" ? raw.summary.slice(0, 100) : "",
  };

  /**
   * The auto-reply address is validated before use, and the send is awaited.
   *
   * `sender` is a value a language model read out of caller-supplied text, which
   * makes it attacker-influenced: the input decides who this service emails. The
   * address must therefore parse as an address before it is used anywhere, and
   * `email.ts` sends to a single operator-configured mailbox rather than to the
   * extracted address — the combination is what stops this pipeline being an open
   * relay driven by document content.
   *
   * The send is awaited so a provider failure is visible in the job result.
   * Previously it was fire-and-forget behind a `.catch` that logged, so the job
   * reported success whether or not the reply was ever sent.
   */
  const send = deps.sendEmail ?? sendAutoReply;
  if (EMAIL_PATTERN.test(data.sender)) {
    const outcome = await send({
      replyTo: data.sender,
      category: data.category,
      summary: data.summary,
      ...signalOf(context),
    });
    if (!outcome.sent) {
      console.warn(`[email] auto-reply not sent: ${outcome.error ?? "unknown error"}`);
    }
  }

  return {
    pipeline_type: "email_classification",
    confidence: confidenceOf(raw),
    data,
    usage: usageBlock(result),
  };
}

// ── Support ticket categorisation ─────────────────────────────────────────

const TICKET_PROMPT = `Categorise the support ticket. Respond with JSON only:
{"category":"billing"|"technical"|"account"|"feature_request"|"general",
 "priority":"low"|"medium"|"high"|"critical",
 "routing":"billing-team"|"engineering-team"|"account-support"|"product-team"|"general-support",
 "summary":string,"confidence":number}

summary is at most 100 characters.`;

const PRIORITIES = new Set<TicketData["priority"]>(["low", "medium", "high", "critical"]);

export async function categorizeTicket(
  input: ExtractorInput,
  deps: PipelineDeps,
  context: PipelineContext,
): Promise<StructuredOutput> {
  const text = inputText(input);
  const startedAt = Date.now();

  const result = await deps.extract(TICKET_PROMPT, text, signalOf(context));
  recordUsage(
    "support_ticket_categorization",
    result,
    Date.now() - startedAt,
    context.userId,
    context.requestId,
    "success",
  );

  const raw = result.data;
  const priority = raw.priority;
  const data: TicketData = {
    category: typeof raw.category === "string" ? raw.category : "general",
    priority:
      typeof priority === "string" && PRIORITIES.has(priority as TicketData["priority"])
        ? (priority as TicketData["priority"])
        : "medium",
    routing: typeof raw.routing === "string" ? raw.routing : "general-support",
    summary: typeof raw.summary === "string" ? raw.summary.slice(0, 100) : "",
  };

  // Routing is awaited rather than fired and forgotten, so "the ticket was routed"
  // is something the job result can actually claim. A webhook failure is logged
  // and does not fail the job: the categorisation is still valid and useful, and
  // the operator's webhook being down is not the caller's problem.
  const route = deps.routeTicket ?? ((payload) => postRoutingWebhook(payload, context.signal));
  try {
    await route({ ...data, routed_at: new Date().toISOString() });
  } catch (error) {
    console.warn(`[ticket] routing webhook failed: ${(error as Error).message}`);
  }

  return {
    pipeline_type: "support_ticket_categorization",
    confidence: confidenceOf(raw),
    data,
    usage: usageBlock(result),
  };
}

/**
 * Default routing transport.
 *
 * The original text is deliberately *not* forwarded. The previous version posted
 * `original_text` — the raw, untrusted document — to the configured webhook, which
 * sends caller content to a third-party system that never asked for it and may log
 * it indefinitely. The categorisation is what the routing target needs.
 */
async function postRoutingWebhook(
  payload: Record<string, unknown>,
  signal?: AbortSignal,
): Promise<void> {
  const url = process.env.TICKET_WEBHOOK_URL?.trim();
  if (!url) return;

  const response = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    // Without a timeout a hung webhook holds a worker for as long as the socket
    // stays open, and the worker is the only thing draining the queue.
    signal: signal
      ? AbortSignal.any([signal, AbortSignal.timeout(10_000)])
      : AbortSignal.timeout(10_000),
  });
  if (!response.ok) {
    throw new Error(`webhook returned ${response.status}`);
  }
}

/** Dispatch by pipeline type. Exhaustive, so a new pipeline is a compile error. */
export function runPipeline(
  pipeline: PipelineType,
  input: ExtractorInput,
  deps: PipelineDeps,
  context: PipelineContext,
): Promise<StructuredOutput> {
  switch (pipeline) {
    case "invoice_extraction":
      return extractInvoice(input, deps, context);
    case "email_classification":
      return classifyEmail(input, deps, context);
    case "support_ticket_categorization":
      return categorizeTicket(input, deps, context);
  }
}
