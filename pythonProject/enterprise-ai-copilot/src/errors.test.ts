import { describe, expect, it } from "vitest";
import { HttpError, isHttpError, toErrorResponse } from "./errors.js";

/**
 * The error envelope is the one contract every endpoint shares, so the mapping
 * from "something was thrown" to "a status and a stable code" is worth testing
 * directly rather than only through handlers.
 */
describe("HttpError", () => {
  it("carries a status, a machine-readable code and a message", () => {
    const error = new HttpError(413, "payload_too_large", "Body is too large");

    expect(error.status).toBe(413);
    expect(error.code).toBe("payload_too_large");
    expect(error.message).toBe("Body is too large");
    // `name` matters: it is what appears in a stack trace and in logs.
    expect(error.name).toBe("HttpError");
    expect(error).toBeInstanceOf(Error);
  });

  it("narrows only its own type", () => {
    expect(isHttpError(new HttpError(400, "bad", "x"))).toBe(true);
    for (const value of [new Error("plain"), "a string", null, undefined, 42, {}]) {
      expect(isHttpError(value), String(value)).toBe(false);
    }
  });
});

describe("toErrorResponse", () => {
  it("passes an HttpError through with its own status and code", () => {
    expect(toErrorResponse(new HttpError(403, "forbidden", "Not allowed"))).toEqual({
      status: 403,
      body: { error: "Not allowed", code: "forbidden" },
    });
  });

  it("maps an ordinary Error to a 500 while keeping its message", () => {
    // The message is kept because it is the only clue about what actually broke;
    // the code is generic because nothing has classified it.
    expect(toErrorResponse(new Error("connection reset"))).toEqual({
      status: 500,
      body: { error: "connection reset", code: "internal_error" },
    });
  });

  it("handles a thrown non-Error without producing 'undefined' as the message", () => {
    // `throw "boom"` and `throw {}` are legal, and a naive `error.message` here
    // would put the string "undefined" in front of the caller.
    for (const thrown of ["boom", null, undefined, 42, { detail: "nope" }, Symbol("s")]) {
      expect(toErrorResponse(thrown)).toEqual({
        status: 500,
        body: { error: "Unexpected server error", code: "internal_error" },
      });
    }
  });
});
