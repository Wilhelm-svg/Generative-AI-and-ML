export const PIPELINE_TYPES = [
  "invoice_extraction",
  "email_classification",
  "support_ticket_categorization",
] as const;

export type PipelineType = (typeof PIPELINE_TYPES)[number];

export function isPipelineType(value: unknown): value is PipelineType {
  return typeof value === "string" && (PIPELINE_TYPES as readonly string[]).includes(value);
}

export type JobStatus = "pending" | "processing" | "completed" | "failed";

export interface Job {
  job_id: string;
  user_id: string;
  pipeline_type: PipelineType;
  status: JobStatus;
  /** Incremented when a worker claims the job, so a crash still counts. */
  attempts: number;
  created_at: string;
  started_at?: string;
  completed_at?: string;
  input_text?: string;
  input_json?: unknown;
  result?: StructuredOutput;
  error?: string;
}

export interface StructuredOutput {
  pipeline_type: PipelineType;
  /**
   * The model's own confidence, clamped to [0, 1].
   *
   * Reported separately from `verification` below, because the two answer
   * different questions: confidence is what the model claims, verification is
   * what this service checked.
   */
  confidence: number;
  data: InvoiceData | EmailData | TicketData;
  /** Present for pipelines that can check the model's output. See verification.ts. */
  verification?: VerificationReport;
  /** Token usage and cost for the extraction call that produced this output. */
  usage?: { tokensIn: number; tokensOut: number; model: string; costUsd: number };
}

/**
 * The result of checking a model's output against the text it came from.
 *
 * This exists because the alternative was the previous approach: a 40-line system
 * prompt containing shouty capitals, tick and cross emoji, and four worked
 * examples, all pleading with the model not to drop leading digits from currency
 * amounts. That prompt is evidence the problem was real and that prompting was
 * not solving it. Checking the answer afterwards does.
 */
export interface VerificationReport {
  /** False when any check below failed. */
  passed: boolean;
  checks: VerificationCheck[];
}

export interface VerificationCheck {
  name: string;
  passed: boolean;
  detail?: string;
}

export interface InvoiceData {
  vendor: string;
  invoice_number?: string;
  amount: number;
  currency: string;
  date: string;
  line_items: { description: string; amount: number }[];
}

export interface EmailData {
  category: string;
  intent: string;
  urgency?: string;
  sender: string;
  summary: string;
}

export interface TicketData {
  category: string;
  priority: "low" | "medium" | "high" | "critical";
  routing: string;
  summary: string;
}
