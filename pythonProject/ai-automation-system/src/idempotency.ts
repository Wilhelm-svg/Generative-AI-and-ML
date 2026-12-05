/**
 * Deterministic keys for the two side effects a pipeline can have.
 *
 * Both effects used to run before `completeJob`, with nothing identifying them. A
 * crash, a timeout or a database error between the send and the completion write,
 * or a sweep re-queue of the stalled row, ran the pipeline again and sent a second
 * email or created a second ticket.
 *
 * The key is derived from the job id, the pipeline and the kind of effect, so every
 * attempt at the same job produces the same key. It is sent as Resend's
 * `Idempotency-Key` and as the Standard Webhooks `webhook-id`. Both sides use it to
 * deduplicate, within their own windows: that is deduplication, not exactly-once
 * delivery (see the README).
 *
 * The shape follows Resend's own suggestion, `<event-type>/<entity-id>`, and stays
 * well inside its 256-character limit for a UUID job id.
 */
import type { PipelineType } from "./types.js";

export type SideEffectKind = "email-reply" | "ticket-routing";

export function sideEffectKey(jobId: string, pipeline: PipelineType, kind: SideEffectKind): string {
  return `${kind}/${jobId}/${pipeline}`;
}
