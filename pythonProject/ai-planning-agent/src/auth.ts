/**
 * This service's JWT verifier.
 *
 * The implementation lives in `shared/auth.ts` so that every service verifies
 * signatures with the same audited code path. What is service-specific is the
 * issuer — a token minted for the copilot must not be accepted here — and the
 * HTTP error type raised on failure.
 */

import { createJwtAuth, type JwtAuth, type TokenPayload } from "../../shared/auth.js";
import { HttpError } from "./errors.js";

const auth = createJwtAuth("ai-planning-agent");

export type { TokenPayload };

// Wrapped rather than re-exported directly, so the methods are never detached
// from their closure (which is what holds the ephemeral signing key).
export const generateToken: JwtAuth["generateToken"] = (payload, expiresInSeconds) =>
  auth.generateToken(payload, expiresInSeconds);

export const verifyToken: JwtAuth["verifyToken"] = (token) => auth.verifyToken(token);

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
