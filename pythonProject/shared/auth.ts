/**
 * JWT authentication (HS256) with no external dependencies.
 *
 * Shared by every service that needs bearer auth. It lives here rather than
 * being copied per service because a second copy of signature verification is a
 * second place for a downgrade bug to hide — and the one that does not get the
 * fix is the one an attacker finds.
 *
 * Tokens are standard three-segment JWTs —
 * `base64url(header).base64url(claims).base64url(signature)` — so they can be
 * inspected with any JWT tooling. Verification is strict:
 *
 *   - the `alg` header must be exactly HS256, which rejects the classic
 *     `{"alg":"none"}` forgery and algorithm-confusion attacks;
 *   - the signature is compared in constant time;
 *   - `exp` is mandatory and enforced, with 30 seconds of clock-skew tolerance;
 *     `nbf` and `iat`, when present, must not lie in the future beyond that
 *     tolerance;
 *   - under NODE_ENV=production a configured JWT_SECRET must be >= 32 bytes;
 *   - the issuer must match the service that created the verifier, so a token
 *     minted for one service is not accepted by its siblings.
 *
 * There is deliberately no "development mode" that accepts unsigned tokens.
 */

import { createHmac, randomBytes, timingSafeEqual } from "node:crypto";
import { ROLES, toolsForRole, type Role } from "./security.js";

const ALGORITHM = "HS256";
const DEFAULT_TTL_SECONDS = 3600;

/** Minimum JWT_SECRET length, in bytes, when NODE_ENV=production (RFC 7518 §3.2: HS256 key >= 256 bits). */
export const MIN_PRODUCTION_SECRET_BYTES = 32;

/** Tolerance for clock drift between the issuing and verifying hosts. */
export const CLOCK_SKEW_SECONDS = 30;

export interface TokenPayload {
  userId: string;
  role: Role;
  allowedTools: string[];
}

interface JwtHeader {
  alg: string;
  typ: string;
}

interface JwtClaims {
  iss: string;
  sub: string;
  role: Role;
  tools?: string[];
  iat: number;
  exp: number;
  nbf?: number;
}

export interface JwtAuth {
  /**
   * Issue a signed token. `allowedTools` defaults to the tools granted to the
   * role by the shared RBAC table, so tool permissions have a single source of
   * truth instead of being asserted independently by the caller.
   */
  generateToken(
    payload: { userId: string; role: Role; allowedTools?: string[] },
    expiresInSeconds?: number,
  ): string;
  /** Verify a token's signature and claims. Returns null for any invalid token. */
  verifyToken(token: string | undefined | null): TokenPayload | null;
}

function encodeSegment(value: object): string {
  return Buffer.from(JSON.stringify(value), "utf-8").toString("base64url");
}

function decodeSegment<T>(segment: string): T | null {
  try {
    return JSON.parse(Buffer.from(segment, "base64url").toString("utf-8")) as T;
  } catch {
    return null;
  }
}

function isRole(value: unknown): value is Role {
  return typeof value === "string" && (ROLES as readonly string[]).includes(value);
}

/** Refuse a short secret when NODE_ENV=production. Other environments are unrestricted. */
function assertSecretStrength(secret: string): void {
  if (
    process.env.NODE_ENV === "production" &&
    Buffer.byteLength(secret, "utf-8") < MIN_PRODUCTION_SECRET_BYTES
  ) {
    throw new Error(
      `JWT_SECRET must be at least ${MIN_PRODUCTION_SECRET_BYTES} bytes when NODE_ENV=production. ` +
        "Generate one with: node -e \"console.log(require('crypto').randomBytes(32).toString('hex'))\"",
    );
  }
}

/** A registered time claim, if present, must be a finite number. */
function isOptionalTimestamp(value: unknown): boolean {
  return value === undefined || (typeof value === "number" && Number.isFinite(value));
}

/**
 * Build a verifier bound to one issuer.
 *
 * @param issuer value written to and required in the `iss` claim.
 */
export function createJwtAuth(issuer: string): JwtAuth {
  let ephemeralSecret: string | null = null;

  // Fail at startup, not on the first request, when a configured secret is weak.
  if (process.env.JWT_SECRET) assertSecretStrength(process.env.JWT_SECRET);

  /**
   * Read the signing secret at call time rather than module load time, so that
   * configuration is not baked in by import order.
   *
   * When JWT_SECRET is absent a random key is generated for the lifetime of the
   * process. Verification stays fully enforced — there is no unsigned-token
   * path — but tokens do not survive a restart and cannot be shared across
   * replicas, so JWT_SECRET must be set for any real deployment.
   */
  function signingSecret(): string {
    const configured = process.env.JWT_SECRET;
    if (configured) {
      assertSecretStrength(configured);
      return configured;
    }

    if (ephemeralSecret === null) {
      ephemeralSecret = randomBytes(32).toString("hex");
      console.warn(
        "[auth] JWT_SECRET is not set — generated an ephemeral signing key. " +
          "Tokens are still signed and verified, but every restart invalidates " +
          "previously issued tokens and replicas will not accept each other's. " +
          "Set JWT_SECRET in production.",
      );
    }
    return ephemeralSecret;
  }

  function sign(signingInput: string): string {
    return createHmac("sha256", signingSecret()).update(signingInput).digest("base64url");
  }

  function signaturesMatch(signingInput: string, providedSignature: string): boolean {
    let provided: Buffer;
    try {
      provided = Buffer.from(providedSignature, "base64url");
    } catch {
      return false;
    }
    const expected = Buffer.from(sign(signingInput), "base64url");
    // timingSafeEqual throws on length mismatch, so guard first. The length of a
    // HMAC-SHA256 digest is not secret, so this leaks nothing useful.
    if (provided.length !== expected.length) return false;
    return timingSafeEqual(provided, expected);
  }

  return {
    generateToken(payload, expiresInSeconds = DEFAULT_TTL_SECONDS) {
      if (!payload.userId) throw new Error("Cannot issue a token without a userId");
      if (!isRole(payload.role)) throw new Error(`Unknown role: ${String(payload.role)}`);

      const issuedAt = Math.floor(Date.now() / 1000);
      const header: JwtHeader = { alg: ALGORITHM, typ: "JWT" };
      const claims: JwtClaims = {
        iss: issuer,
        sub: payload.userId,
        role: payload.role,
        tools: payload.allowedTools ?? toolsForRole(payload.role),
        iat: issuedAt,
        exp: issuedAt + expiresInSeconds,
      };

      const signingInput = `${encodeSegment(header)}.${encodeSegment(claims)}`;
      return `${signingInput}.${sign(signingInput)}`;
    },

    verifyToken(token) {
      if (typeof token !== "string" || token.length === 0) return null;

      const segments = token.split(".");
      if (segments.length !== 3) return null;

      const [encodedHeader, encodedClaims, providedSignature] = segments;

      const header = decodeSegment<JwtHeader>(encodedHeader);
      if (!header || header.alg !== ALGORITHM || header.typ !== "JWT") return null;

      if (!signaturesMatch(`${encodedHeader}.${encodedClaims}`, providedSignature)) return null;

      const claims = decodeSegment<JwtClaims>(encodedClaims);
      if (!claims) return null;
      if (claims.iss !== issuer) return null;
      if (typeof claims.sub !== "string" || claims.sub.length === 0) return null;
      if (!isRole(claims.role)) return null;
      const now = Math.floor(Date.now() / 1000);
      if (typeof claims.exp !== "number" || !Number.isFinite(claims.exp)) return null;
      if (now >= claims.exp + CLOCK_SKEW_SECONDS) return null;
      // nbf and iat are optional, but when present they must be sane: a token
      // that is not yet valid, or claims to be issued in the future, is refused.
      if (!isOptionalTimestamp(claims.nbf) || !isOptionalTimestamp(claims.iat)) return null;
      if (claims.nbf !== undefined && now + CLOCK_SKEW_SECONDS < claims.nbf) return null;
      if (claims.iat !== undefined && now + CLOCK_SKEW_SECONDS < claims.iat) return null;

      const tools = Array.isArray(claims.tools)
        ? claims.tools.filter((tool): tool is string => typeof tool === "string")
        : toolsForRole(claims.role);

      return { userId: claims.sub, role: claims.role, allowedTools: tools };
    },
  };
}
