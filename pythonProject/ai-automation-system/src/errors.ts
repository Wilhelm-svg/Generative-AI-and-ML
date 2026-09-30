/**
 * Structured error type shared by every endpoint.
 *
 * The platform contract is that no request ever fails silently and every failure
 * reaches the client as JSON carrying a stable machine-readable `code` alongside
 * the human-readable message. This service previously answered `{ error: string }`
 * with the raw `Error.message` from whatever threw — which both broke the contract
 * its siblings honour and handed Postgres connection strings to callers.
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
 * Narrow an unknown thrown value to an HTTP status + code + message.
 *
 * Anything that is not an `HttpError` is a bug rather than a known condition, so
 * it becomes a generic 500. The original message is deliberately *not* forwarded:
 * a driver error names the host, port and database, and a stack-adjacent message
 * can name internal paths. `sendError` logs it against the correlation id instead,
 * so an operator can still find it.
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
