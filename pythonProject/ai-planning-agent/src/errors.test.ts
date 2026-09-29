import { describe, expect, it } from "vitest";
import { HttpError, isHttpError, toErrorResponse } from "./errors.js";

/**
 * The error envelope is the one contract every endpoint shares, so the mapping
 * from "something was thrown" to "a status and a stable code" is worth testing
 * directly rather than only through handlers.
 */
describe("HttpError", () => {
  it("carries a status, a machine-readable code and a message", () => {
    const error = new HttpError(502, "invalid_plan", "Planner returned no steps");

    expect(error.status).toBe(502);
    expect(error.code).toBe("invalid_plan");
    expect(error.message).toBe("Planner returned no steps");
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
    // 502 invalid_plan is the agent's most load-bearing use of this: a plan the
    // model could not produce validly is an upstream fault, not a 500 here.
    expect(toErrorResponse(new HttpError(502, "invalid_plan", "Unknown tool 'shell'"))).toEqual({
      status: 502,
      body: { error: "Unknown tool 'shell'", code: "invalid_plan" },
    });
  });

  it("maps an ordinary Error to a 500 while keeping its message", () => {
    expect(toErrorResponse(new Error("connection reset"))).toEqual({
      status: 500,
      body: { error: "connection reset", code: "internal_error" },
    });
  });

  it("handles a thrown non-Error without producing 'undefined' as the message", () => {
    // A tool that rejects with a bare string is a real case the executor has to
    // survive, and a naive `error.message` would surface "undefined" to the caller.
    for (const thrown of ["boom", null, undefined, 42, { detail: "nope" }, Symbol("s")]) {
      expect(toErrorResponse(thrown)).toEqual({
        status: 500,
        body: { error: "Unexpected server error", code: "internal_error" },
      });
    }
  });
});
