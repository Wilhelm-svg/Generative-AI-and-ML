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
