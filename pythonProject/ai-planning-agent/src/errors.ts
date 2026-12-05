/**
 * Structured error type shared by every endpoint.
 *
 * The platform contract is that no request ever fails silently and every
 * failure reaches the client as JSON carrying a stable machine-readable
 * `code` alongside the human-readable message.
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

/**
 * A tool refused its input or the request broke a policy (unsafe expression,
 * blocked method, SSRF refusal). The same input fails the same way every time,
 * so retrying it is wasted work, and it says nothing about the tool's health.
 * The executor therefore neither retries it nor counts it toward the breaker,
 * which is shared by every caller.
 */
export class ToolInputError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "ToolInputError";
  }
}

/**
 * The caller-chosen destination of an `http-api` call could not be reached:
 * connection refused or reset, a timeout, a DNS failure. That says something
 * about the host the model was pointed at, not about this service's own
 * dependencies, so the executor still retries it but does not count it toward
 * the tool's breaker. The breaker is process-global and shared by every tenant:
 * five tasks that GET a closed port would otherwise open it for everyone.
 */
export class DestinationError extends Error {
  constructor(message: string, options?: { cause?: unknown }) {
    super(message, options);
    this.name = "DestinationError";
  }
}

export function isHttpError(error: unknown): error is HttpError {
  return error instanceof HttpError;
}

/** Narrow an unknown thrown value to an HTTP status + code + message. */
export function toErrorResponse(error: unknown): {
  status: number;
  body: { error: string; code: string };
} {
  if (isHttpError(error)) {
    return { status: error.status, body: { error: error.message, code: error.code } };
  }
  return {
    status: 500,
    body: {
      error: error instanceof Error ? error.message : "Unexpected server error",
      code: "internal_error",
    },
  };
}
