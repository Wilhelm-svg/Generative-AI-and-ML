import { describe, expect, it } from "vitest";
import { authenticate, generateToken, verifyToken } from "./auth.js";
import { HttpError } from "./errors.js";

/** Re-sign a token's segments with a different secret to forge one. */
function tamperPayload(token: string, changes: Record<string, unknown>): string {
  const [header, payload, signature] = token.split(".");
  const claims = JSON.parse(Buffer.from(payload, "base64url").toString("utf-8"));
  const forged = Buffer.from(JSON.stringify({ ...claims, ...changes }), "utf-8").toString(
    "base64url",
  );
  return `${header}.${forged}.${signature}`;
}

describe("JWT issuing and verification", () => {
  it("issues a three-segment HS256 token that verifies back to its claims", () => {
    const token = generateToken({ userId: "alice", role: "admin" });
    expect(token.split(".")).toHaveLength(3);

    const header = JSON.parse(Buffer.from(token.split(".")[0], "base64url").toString("utf-8"));
    expect(header).toEqual({ alg: "HS256", typ: "JWT" });

    const payload = verifyToken(token);
    expect(payload?.userId).toBe("alice");
    expect(payload?.role).toBe("admin");
  });

  it("rejects missing, empty and structurally invalid tokens", () => {
    expect(verifyToken(undefined)).toBeNull();
    expect(verifyToken("")).toBeNull();
    expect(verifyToken("not-a-jwt")).toBeNull();
    // Two segments was the old homegrown format; it must no longer be accepted.
    expect(verifyToken("abc.def")).toBeNull();
  });

  it("rejects a token whose claims were altered after signing", () => {
    const token = generateToken({ userId: "bob", role: "readonly" });
    expect(verifyToken(tamperPayload(token, { role: "admin" }))).toBeNull();
    expect(verifyToken(tamperPayload(token, { sub: "attacker" }))).toBeNull();
  });

  it("rejects the alg:none forgery", () => {
    const header = Buffer.from(JSON.stringify({ alg: "none", typ: "JWT" })).toString("base64url");
    const claims = Buffer.from(
      JSON.stringify({
        iss: "enterprise-ai-copilot",
        sub: "attacker",
        role: "admin",
        iat: Math.floor(Date.now() / 1000),
        exp: Math.floor(Date.now() / 1000) + 3600,
      }),
    ).toString("base64url");

    expect(verifyToken(`${header}.${claims}.`)).toBeNull();
    expect(verifyToken(`${header}.${claims}.anything`)).toBeNull();
  });

  it("rejects an expired token", () => {
    const expired = generateToken({ userId: "carol", role: "user" }, -1);
    expect(verifyToken(expired)).toBeNull();
  });

  it("derives tool permissions from the role", () => {
    expect(verifyToken(generateToken({ userId: "u", role: "admin" }))?.allowedTools).toEqual([
      "send_email",
      "write_db_record",
    ]);
    // readonly may chat but must not be handed any action tools.
    expect(verifyToken(generateToken({ userId: "u", role: "readonly" }))?.allowedTools).toEqual([]);
  });

  it("authenticate throws a 401 HttpError instead of returning null", () => {
    expect(() => authenticate(undefined)).toThrow(HttpError);
    try {
      authenticate("garbage");
      expect.unreachable("authenticate should have thrown");
    } catch (error) {
      expect((error as HttpError).status).toBe(401);
      expect((error as HttpError).code).toBe("unauthorized");
    }
  });
});
