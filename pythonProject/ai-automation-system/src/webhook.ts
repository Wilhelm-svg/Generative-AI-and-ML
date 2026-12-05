/**
 * Standard Webhooks signing for the ticket-routing webhook.
 *
 * Spec: https://github.com/standard-webhooks/standard-webhooks/blob/main/spec/standard-webhooks.md
 *
 * The routing webhook used to be an unauthenticated POST: a receiver could not tell
 * this service from anyone who had found the URL, and had no event id to
 * deduplicate on. A signed request carries three headers:
 *
 *   webhook-id         identifies the event and stays the same across every retry
 *                      of it, which is what a receiver deduplicates on
 *   webhook-timestamp  integer unix seconds of this attempt
 *   webhook-signature  `v1,` + base64(HMAC-SHA256(key, `${id}.${timestamp}.${body}`))
 *
 * The key is the base64-decoded part of the secret after its `whsec_` prefix, and
 * the spec asks for 24 to 64 random bytes.
 */
import { createHmac } from "node:crypto";

const SECRET_PREFIX = "whsec_";
const MIN_SECRET_BYTES = 24;
const MAX_SECRET_BYTES = 64;

/** Decode `whsec_<base64>` to the HMAC key, rejecting anything the spec does not allow. */
export function parseWebhookSecret(secret: string): Buffer {
  if (!secret.startsWith(SECRET_PREFIX)) {
    throw new Error(`WEBHOOK_SECRET must start with ${SECRET_PREFIX}`);
  }
  const encoded = secret.slice(SECRET_PREFIX.length);
  if (!/^[A-Za-z0-9+/]+={0,2}$/.test(encoded)) {
    throw new Error("WEBHOOK_SECRET is not valid base64 after the whsec_ prefix");
  }
  const key = Buffer.from(encoded, "base64");
  if (key.length < MIN_SECRET_BYTES || key.length > MAX_SECRET_BYTES) {
    throw new Error(
      `WEBHOOK_SECRET must decode to ${MIN_SECRET_BYTES}-${MAX_SECRET_BYTES} bytes, got ${key.length}`,
    );
  }
  return key;
}

/**
 * The three Standard Webhooks headers for one attempt.
 *
 * The id may not contain `.`: the signed content is joined with full stops, and the
 * spec warns that an id or timestamp that can contain one allows a crafted message
 * to be re-split into a different (id, timestamp, body).
 */
export function signedWebhookHeaders(
  secret: string,
  id: string,
  body: string,
  nowMs: number = Date.now(),
): Record<string, string> {
  if (id.length === 0 || id.includes(".")) {
    throw new Error("webhook id must be non-empty and must not contain '.'");
  }
  const key = parseWebhookSecret(secret);
  const timestamp = String(Math.floor(nowMs / 1000));
  const signature = createHmac("sha256", key).update(`${id}.${timestamp}.${body}`).digest("base64");
  return {
    "webhook-id": id,
    "webhook-timestamp": timestamp,
    "webhook-signature": `v1,${signature}`,
  };
}

/**
 * Whether the environment can sign. Used at startup to say so loudly, because an
 * unsigned webhook is refused rather than sent (see `postRoutingWebhook`).
 */
export function webhookSecretProblem(secret: string | undefined): string | null {
  if (!secret?.trim()) return "WEBHOOK_SECRET is not set";
  try {
    parseWebhookSecret(secret.trim());
    return null;
  } catch (error) {
    return (error as Error).message;
  }
}
