/**
 * Auto-reply delivery via Resend.
 *
 * The address extracted from a document is never used as a recipient. It is
 * reported in the body of a message sent to one operator-configured mailbox
 * (`EMAIL_RECIPIENT`), because the "sender" of a classified email is a value a
 * language model read out of caller-supplied text — so letting it choose the
 * recipient would make this pipeline an open relay steered by document content.
 * Anyone could submit `From: victim@example.com` and have this service mail them.
 *
 * That indirection already existed, but the extracted address was interpolated
 * straight into the `subject` header, which is a header-injection vector: a
 * newline in the value ends the header and starts another. It is sanitised here.
 */

export interface EmailResult {
  sent: boolean;
  id?: string;
  error?: string;
}

export interface AutoReplyRequest {
  /** The address the original message claimed to come from. Never a recipient. */
  replyTo: string;
  category: string;
  summary: string;
  /** Cancels the send when the job that asked for it times out. */
  signal?: AbortSignal;
  /**
   * Sent as Resend's `Idempotency-Key`, so a re-run of the same job does not send a
   * second email. Resend remembers a key for 24 hours; after that a repeat sends.
   * https://resend.com/docs/dashboard/emails/idempotency-keys
   */
  idempotencyKey?: string;
}

export type EmailSender = (request: AutoReplyRequest) => Promise<EmailResult>;

const RESEND_ENDPOINT = "https://api.resend.com/emails";
const REQUEST_TIMEOUT_MS = 15_000;

const TEMPLATES: Record<string, { subject: string; body: (summary: string) => string }> = {
  complaint: {
    subject: "We have received your complaint",
    body: (summary) =>
      `Thank you for reaching out. A member of our team will respond within 24 hours.\n\n` +
      `Your message: "${summary}"\n\nWe apologise for any inconvenience caused.`,
  },
  support: {
    subject: "Support request received",
    body: (summary) =>
      `Thank you for contacting support. Your request has been logged.\n\n` +
      `Your request: "${summary}"\n\nExpected response time: 4-8 business hours.`,
  },
  inquiry: {
    subject: "Thanks for your inquiry",
    body: (summary) =>
      `Thank you for your inquiry. Our team will be in touch within one business day.\n\n` +
      `Your inquiry: "${summary}"`,
  },
  spam: {
    subject: "Message filed",
    body: () => `This message was classified as spam and no action was taken.`,
  },
  other: {
    subject: "Message received",
    body: (summary) => `Thank you for your message.\n\nYour message: "${summary}"`,
  },
};

/** Own keys only: a Map has no prototype chain to fall through. */
const TEMPLATE_BY_CATEGORY = new Map(Object.entries(TEMPLATES));

/**
 * Strip anything that could terminate a header or inflate the value.
 *
 * CR and LF are the injection characters; the length bound stops a long extracted
 * value from pushing the real subject out of view in a mail client.
 */
function headerSafe(value: string): string {
  // eslint-disable-next-line no-control-regex
  return value.replace(/[\r\n\u0000]/g, " ").slice(0, 120);
}

export async function sendAutoReply(request: AutoReplyRequest): Promise<EmailResult> {
  const apiKey = process.env.RESEND_API_KEY?.trim();
  if (!apiKey) {
    return { sent: false, error: "RESEND_API_KEY is not configured — the email tool is disabled" };
  }

  // Resend's free tier only delivers to a verified address, so the demo stack
  // routes every reply to one mailbox. This is also the control that keeps
  // document content from choosing a recipient.
  const recipient = process.env.EMAIL_RECIPIENT?.trim();
  if (!recipient) {
    return { sent: false, error: "EMAIL_RECIPIENT is not configured — no verified mailbox to use" };
  }

  // A Map, not `TEMPLATES[category] ?? other`: the category is model output, and
  // "constructor" or "toString" resolve through the prototype to a function with no
  // `body`, which threw below and lost the email.
  const template = TEMPLATE_BY_CATEGORY.get(request.category) ?? TEMPLATES.other;
  const from = process.env.EMAIL_FROM?.trim() || "AI Automation <onboarding@resend.dev>";
  const claimedSender = headerSafe(request.replyTo);

  try {
    const response = await fetch(RESEND_ENDPOINT, {
      method: "POST",
      headers: {
        Authorization: `Bearer ${apiKey}`,
        "Content-Type": "application/json",
        ...(request.idempotencyKey === undefined
          ? {}
          : { "Idempotency-Key": request.idempotencyKey }),
      },
      body: JSON.stringify({
        from,
        to: [recipient],
        subject: `[Auto-reply for ${claimedSender}] ${template.subject}`,
        text:
          `This auto-reply would be addressed to: ${claimedSender}\n` +
          `It is delivered to the configured mailbox instead, because the address above was ` +
          `extracted from untrusted document content.\n\n${template.body(request.summary)}`,
      }),
      signal: request.signal
        ? AbortSignal.any([request.signal, AbortSignal.timeout(REQUEST_TIMEOUT_MS)])
        : AbortSignal.timeout(REQUEST_TIMEOUT_MS),
    });

    if (!response.ok) {
      // Length-bounded, and the status is kept because it is the actionable part:
      // 403 is an unverified sender, 429 is the tier limit.
      const detail = await response.text().catch(() => "");
      return { sent: false, error: `Resend responded ${response.status}: ${detail.slice(0, 200)}` };
    }

    const payload = (await response.json()) as { id?: string };
    return { sent: true, ...(payload.id === undefined ? {} : { id: payload.id }) };
  } catch (error) {
    return { sent: false, error: `Resend request failed: ${(error as Error).message}` };
  }
}
