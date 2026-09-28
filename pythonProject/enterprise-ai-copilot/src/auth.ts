/**
 * JWT authentication (HS256) with no external dependencies.
 *
 * Tokens are standard three-segment JWTs — `base64url(header).base64url(claims).base64url(signature)`
 * — so they can be inspected with any JWT tooling. Verification is strict:
 *
 *   - the `alg` header must be exactly HS256, which rejects the classic
 *     `{"alg":"none"}` forgery and algorithm-confusion attacks;
 *   - the signature is compared in constant time;
 *   - `exp` is mandatory and enforced;
 *   - the issuer must match this service.
 *
 * There is deliberately no "development mode" that accepts unsigned tokens.
 * JWT_SECRET is required for the service to start.
 */

import { createHmac, randomBytes, timingSafeEqual } from "node:crypto";
import { HttpError } from "./errors.js";
import { ROLES, toolsForRole, type Role } from "../../shared/security.js";

const ALGORITHM = "HS256";
const ISSUER = "enterprise-ai-copilot";
const DEFAULT_TTL_SECONDS = 3600;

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
}

let ephemeralSecret: string | null = null;

/**
 * Read the signing secret at call time rather than module load time, so that
 * configuration is not baked in by import order.
 *
 * When JWT_SECRET is absent a random key is generated for the lifetime of the
 * process. Verification stays fully enforced — there is no unsigned-token path —
 * but tokens do not survive a restart and cannot be shared across replicas, so
 * JWT_SECRET must be set for any real deployment.
 */
function signingSecret(): string {
  const configured = process.env.JWT_SECRET;
  if (configured) return configured;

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

function sign(signingInput: string): string {
  return createHmac("sha256", signingSecret()).update(signingInput).digest("base64url");
}

function isRole(value: unknown): value is Role {
  return typeof value === "string" && (ROLES as readonly string[]).includes(value);
}

/**
 * Issue a signed token. `allowedTools` defaults to the tools granted to the
 * role by the shared RBAC table, so tool permissions have a single source of
 * truth instead of being asserted independently by the caller.
 */
export function generateToken(
  payload: { userId: string; role: Role; allowedTools?: string[] },
  expiresInSeconds: number = DEFAULT_TTL_SECONDS,
): string {
  if (!payload.userId) throw new Error("Cannot issue a token without a userId");
  if (!isRole(payload.role)) throw new Error(`Unknown role: ${String(payload.role)}`);

  const issuedAt = Math.floor(Date.now() / 1000);
  const header: JwtHeader = { alg: ALGORITHM, typ: "JWT" };
  const claims: JwtClaims = {
    iss: ISSUER,
    sub: payload.userId,
    role: payload.role,
    tools: payload.allowedTools ?? toolsForRole(payload.role),
    iat: issuedAt,
    exp: issuedAt + expiresInSeconds,
  };

  const signingInput = `${encodeSegment(header)}.${encodeSegment(claims)}`;
  return `${signingInput}.${sign(signingInput)}`;
}

/** Verify a token's signature and claims. Returns null for any invalid token. */
export function verifyToken(token: string | undefined | null): TokenPayload | null {
  if (typeof token !== "string" || token.length === 0) return null;

  const segments = token.split(".");
  if (segments.length !== 3) return null;

  const [encodedHeader, encodedClaims, providedSignature] = segments;

  const header = decodeSegment<JwtHeader>(encodedHeader);
  if (!header || header.alg !== ALGORITHM || header.typ !== "JWT") return null;

  if (!signaturesMatch(`${encodedHeader}.${encodedClaims}`, providedSignature)) return null;

  const claims = decodeSegment<JwtClaims>(encodedClaims);
  if (!claims) return null;
  if (claims.iss !== ISSUER) return null;
  if (typeof claims.sub !== "string" || claims.sub.length === 0) return null;
  if (!isRole(claims.role)) return null;
  if (typeof claims.exp !== "number" || Math.floor(Date.now() / 1000) >= claims.exp) return null;

  const tools = Array.isArray(claims.tools)
    ? claims.tools.filter((tool): tool is string => typeof tool === "string")
    : toolsForRole(claims.role);

  return { userId: claims.sub, role: claims.role, allowedTools: tools };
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

/**
 * Extract and verify the bearer token for a request.
 * Throws a 401 HttpError when the token is missing, malformed or expired.
 */
export function authenticate(token: string | undefined | null): TokenPayload {
  const payload = verifyToken(token);
  if (!payload) {
    throw new HttpError(401, "unauthorized", "Missing, invalid or expired bearer token");
  }
  return payload;
}
