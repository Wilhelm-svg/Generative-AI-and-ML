/**
 * This service's JWT verifier.
 *
 * The implementation lives in `shared/auth.ts` so that every service verifies
 * signatures with the same audited code path — HS256 only, so an `alg: none`
 * forgery is rejected; constant-time signature comparison; mandatory `exp`.
 * What is service-specific is the issuer and the HTTP error raised on failure.
 *
 * ── WHY THIS DID NOT EXIST ──────────────────────────────────────────────────
 *
 * Every route on this service was unauthenticated. `POST /predict` ran the
 * model and wrote a row for anonymous callers; `GET /predictions` returned every
 * prediction in the table to anyone, including the full `input_features` of each
 * one — which for this dataset is a customer's contract, tenure, payment method
 * and monthly charges. `GET /telemetry` served the request ledger on the same
 * terms.
 *
 * The root README said so plainly ("One service still has no authentication"),
 * which is better than hiding it, but it was the last service on the platform
 * where a `readonly` token meant nothing because there were no tokens at all.
 *
 * ── WHY THE ISSUER MATTERS ──────────────────────────────────────────────────
 *
 * Every service in this deployment signs with the same `JWT_SECRET`, so a token
 * minted anywhere has a valid signature everywhere. The `iss` claim is the only
 * thing that makes a token non-portable: without this check, a `user` token from
 * the copilot would silently be a `user` token here. The cross-service contract
 * suite asserts the rejection in both directions.
 */

import { createJwtAuth, type JwtAuth, type TokenPayload } from "../../shared/auth.js";
import { HttpError } from "./errors.js";

const auth = createJwtAuth("ai-decision-system");

export type { TokenPayload };

// Wrapped rather than re-exported directly: `export const x = auth.x` detaches
// the method from its receiver, which is a latent bug the moment the
// implementation starts using `this`.
export const generateToken: JwtAuth["generateToken"] = (payload, expiresInSeconds) =>
  auth.generateToken(payload, expiresInSeconds);

export const verifyToken: JwtAuth["verifyToken"] = (token) => auth.verifyToken(token);

/**
 * Extract and verify the bearer token for a request.
 * Throws a 401 `HttpError` when the token is missing, malformed or expired.
 */
export function authenticate(token: string | undefined | null): TokenPayload {
  const payload = verifyToken(token);
  if (!payload) {
    throw new HttpError(401, "unauthorized", "Missing, invalid or expired bearer token");
  }
  return payload;
}

/**
 * Whether the demo token issuer is available.
 *
 * `POST /token` mints a signed token for any identity asked for, including
 * `admin`, so it is disabled under `NODE_ENV=production` — which every
 * Dockerfile sets — unless explicitly re-enabled. The local compose stack opts
 * back in, because the documented walkthrough, the smoke script, the evaluation
 * harness and the contract suite all need to mint tokens.
 */
export function tokenEndpointEnabled(): boolean {
  if (process.env.DISABLE_TOKEN_ENDPOINT === "true") return false;
  if (process.env.NODE_ENV !== "production") return true;
  return process.env.ENABLE_DEMO_TOKEN_ENDPOINT === "true";
}
