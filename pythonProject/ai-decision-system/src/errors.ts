/**
 * Structured error type shared by every endpoint.
 *
 * The platform contract is that every failure reaches the client as JSON
 * carrying a stable machine-readable `code` alongside a human-readable message,
 * plus the correlation id for that request.
 *
 * This service answered `{ error: "Not found" }` and, on the `/telemetry` path,
 * `{ error: (err as Error).message }` — the raw message from whatever threw. The
 * first breaks the envelope its four siblings honour, so no shared client or
 * contract test could handle this service alongside them. The second is worse
 * than a broken contract: a `pg` failure message names the host, port and
 * database, so the endpoint forwarded connection details to anonymous callers.
 */
export class HttpError extends Error {
  constructor(
    readonly status: number,
    readonly code: string,
    message: string,
  ) {
    super(message);
    this.name = "HttpError";
  }
}

export function isHttpError(error: unknown): error is HttpError {
  return error instanceof HttpError;
}

/**
 * Narrow an unknown thrown value to an HTTP status, code and message.
 *
 * Anything that is not an `HttpError` is a bug rather than a handled condition,
 * so it becomes a generic 500 and the original message is deliberately not
 * forwarded. The caller gets the condition; the cause goes to stderr beside the
 * correlation id, where an operator can find it.
 */
export function toErrorResponse(error: unknown): {
  status: number;
  body: { error: string; code: string };
} {
  if (isHttpError(error)) {
    return { status: error.status, body: { error: error.message, code: error.code } };
  }
  return {
    status: 500,
    body: { error: "Unexpected server error", code: "internal_error" },
  };
}
