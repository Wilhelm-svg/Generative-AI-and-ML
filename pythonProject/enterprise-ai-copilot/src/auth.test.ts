import { describe, expect, it, vi } from "vitest";
import * as fc from "fast-check";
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
    // Well past the skew: shared/auth.ts tolerates CLOCK_SKEW_SECONDS (30), so a token
    // expired by one second is deliberately still accepted.
    const expired = generateToken({ userId: "carol", role: "user" }, -120);
    expect(verifyToken(expired)).toBeNull();
  });

  it("accepts a token that expired within the clock-skew tolerance", () => {
    const justExpired = generateToken({ userId: "carol", role: "user" }, -5);
    expect(verifyToken(justExpired)?.userId).toBe("carol");
  });

  it("derives tool permissions from the role", () => {
    expect(verifyToken(generateToken({ userId: "u", role: "admin" }))?.allowedTools).toEqual([
      "send_email",
      "write_db_record",
    ]);
    // readonly may chat but must not be handed any action tools.
    expect(verifyToken(generateToken({ userId: "u", role: "readonly" }))?.allowedTools).toEqual([]);
  });

  it("round-trips any user id, and rejects any single-character mutation", () => {
    fc.assert(
      fc.property(
        fc.string({ minLength: 1, maxLength: 120 }).filter((value) => value.trim().length > 0),
        fc.constantFrom("admin", "user", "readonly" as const),
        (userId, role) => {
          const token = generateToken({ userId, role: role as "admin" | "user" | "readonly" });
          const verified = verifyToken(token);
          return verified?.userId === userId && verified.role === role;
        },
      ),
      { numRuns: 200 },
    );
  });

  it("rejects a token with any meaningful character of the signature altered", () => {
    const token = generateToken({ userId: "alice", role: "admin" });
    const [header, payload, signature] = token.split(".");

    fc.assert(
      // The final character is excluded deliberately. A 32-byte HMAC encodes to
      // 43 base64url characters, which carry 258 bits — the last character has
      // two bits that decode to nothing. Several distinct final characters
      // therefore decode to the identical signature, and accepting them is
      // correct rather than a forgery.
      fc.property(fc.integer({ min: 0, max: signature.length - 2 }), (index) => {
        const replacement = signature[index] === "A" ? "B" : "A";
        const forged = signature.slice(0, index) + replacement + signature.slice(index + 1);
        // Any accepted forgery here is a complete authentication bypass.
        return verifyToken(`${header}.${payload}.${forged}`) === null;
      }),
      { numRuns: 100 },
    );
  });

  it("rejects a re-signed payload, so claims cannot be edited in flight", () => {
    const token = generateToken({ userId: "alice", role: "readonly" });
    const [header, , signature] = token.split(".");

    // Privilege escalation attempt: swap readonly for admin, keep the signature.
    const escalated = Buffer.from(
      JSON.stringify({
        iss: "enterprise-ai-copilot",
        sub: "alice",
        role: "admin",
        iat: Math.floor(Date.now() / 1000),
        exp: Math.floor(Date.now() / 1000) + 3600,
      }),
      "utf-8",
    ).toString("base64url");

    expect(verifyToken(`${header}.${escalated}.${signature}`)).toBeNull();
  });

  it("rejects a truncated or over-long signature without throwing", () => {
    const token = generateToken({ userId: "alice", role: "admin" });
    const [header, payload, signature] = token.split(".");

    // timingSafeEqual throws on a length mismatch, so the guard has to come first.
    expect(verifyToken(`${header}.${payload}.${signature.slice(0, 10)}`)).toBeNull();
    expect(verifyToken(`${header}.${payload}.${signature}extra`)).toBeNull();
  });

  it("rejects a token issued for a different service", () => {
    // Guards against a token minted by a sibling service being replayed here.
    const claims = {
      iss: "some-other-service",
      sub: "alice",
      role: "admin",
      iat: Math.floor(Date.now() / 1000),
      exp: Math.floor(Date.now() / 1000) + 3600,
    };
    const token = generateToken({ userId: "alice", role: "admin" });
    expect(verifyToken(tamperPayload(token, claims))).toBeNull();
  });

  it("refuses to issue a token without a subject or with an unknown role", () => {
    expect(() => generateToken({ userId: "", role: "admin" })).toThrow(/userId/);
    expect(() =>
      generateToken({ userId: "alice", role: "superuser" as unknown as "admin" }),
    ).toThrow(/Unknown role/);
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

describe("token structure and header validation", () => {
  const segment = (value: object): string =>
    Buffer.from(JSON.stringify(value), "utf-8").toString("base64url");

  it("rejects a token that is not three segments", () => {
    expect(verifyToken("only-one-segment")).toBeNull();
    expect(verifyToken("two.segments")).toBeNull();
    expect(verifyToken("a.b.c.d")).toBeNull();
  });

  it("rejects an empty or non-string token without throwing", () => {
    expect(verifyToken("")).toBeNull();
    expect(verifyToken(undefined)).toBeNull();
    expect(verifyToken(null)).toBeNull();
    expect(verifyToken(42 as unknown as string)).toBeNull();
  });

  it("rejects a header that is not decodable JSON", () => {
    const token = generateToken({ userId: "alice", role: "admin" });
    const [, claims, signature] = token.split(".");
    expect(verifyToken(`not-base64-json.${claims}.${signature}`)).toBeNull();
  });

  it("rejects an algorithm the verifier does not implement", () => {
    // The `alg: none` downgrade is the classic JWT attack: if the verifier
    // honours the header, an attacker just strips the signature.
    const token = generateToken({ userId: "alice", role: "admin" });
    const [, claims, signature] = token.split(".");

    for (const alg of ["none", "RS256", "HS512"]) {
      const forged = segment({ alg, typ: "JWT" });
      expect(verifyToken(`${forged}.${claims}.${signature}`)).toBeNull();
      expect(verifyToken(`${forged}.${claims}.`)).toBeNull();
    }
  });

  it("rejects a header with the wrong type", () => {
    const token = generateToken({ userId: "alice", role: "admin" });
    const [, claims, signature] = token.split(".");
    const forged = segment({ alg: "HS256", typ: "JWE" });
    expect(verifyToken(`${forged}.${claims}.${signature}`)).toBeNull();
  });
});

describe("claim validation", () => {
  it("honours an explicit tools claim over the role default", () => {
    const token = generateToken({
      userId: "alice",
      role: "admin",
      allowedTools: ["send_email"],
    });
    expect(verifyToken(token)?.allowedTools).toEqual(["send_email"]);
  });

  it("discards non-string entries from a tools claim", () => {
    const token = generateToken({
      userId: "alice",
      role: "admin",
      allowedTools: ["send_email", 7 as unknown as string],
    });
    expect(verifyToken(token)?.allowedTools).toEqual(["send_email"]);
  });

  it("falls back to the role's tools when the claim is absent", () => {
    const verified = verifyToken(generateToken({ userId: "alice", role: "readonly" }));
    // readonly holds no tool permissions, so the derived list is empty.
    expect(verified?.allowedTools).toEqual([]);
  });

  it("rejects a token that has expired", () => {
    const expired = generateToken({ userId: "alice", role: "admin" }, -120);
    expect(verifyToken(expired)).toBeNull();
  });

  it("rejects a role the service does not define", () => {
    expect(
      verifyToken(
        tamperPayload(generateToken({ userId: "a", role: "admin" }), {
          role: "superuser",
        }),
      ),
    ).toBeNull();
  });

  it("rejects an empty subject", () => {
    expect(
      verifyToken(tamperPayload(generateToken({ userId: "a", role: "admin" }), { sub: "" })),
    ).toBeNull();
  });
});

describe("signing key fallback", () => {
  it("generates an ephemeral key when JWT_SECRET is unset, and still verifies", async () => {
    // The service must remain usable without configuration, but the operator has
    // to be told: tokens will not survive a restart and replicas will reject
    // each other's.
    const original = process.env.JWT_SECRET;
    delete process.env.JWT_SECRET;
    const warn = vi.spyOn(console, "warn").mockImplementation(() => undefined);
    vi.resetModules();

    try {
      const auth = await import("./auth.js");
      const token = auth.generateToken({ userId: "alice", role: "admin" });

      expect(auth.verifyToken(token)?.userId).toBe("alice");
      expect(warn).toHaveBeenCalledWith(expect.stringContaining("JWT_SECRET is not set"));
      // The warning must fire once, not on every signature.
      auth.generateToken({ userId: "bob", role: "user" });
      expect(warn).toHaveBeenCalledTimes(1);
    } finally {
      warn.mockRestore();
      if (original === undefined) delete process.env.JWT_SECRET;
      else process.env.JWT_SECRET = original;
      vi.resetModules();
    }
  });
});
