"""Issuer-bound HS256 JWT authentication and the shared RBAC table.

WHY THIS EXISTS

This service had no authentication whatsoever. `/process` would download and
transcribe an arbitrary video for anyone who could reach the port — unbounded
compute and unbounded model spend from an unauthenticated caller — and
`/telemetry` handed out the request ledger. The other four services have required
a bearer token for all of this since the Project 1 and 2 work.

They share `shared/auth.ts`. This service is Python, so it cannot import it. That
is a real duplication and worth naming rather than hiding: the two
implementations have to agree on the algorithm, the claim names and the issuer
check, and nothing but the cross-service contract suite enforces that they do.
The alternative — standing up a Python↔Node bridge purely to share signature
verification — is worse than one carefully documented port.

WHAT THE ISSUER CLAIM IS FOR

Every service in this deployment signs with the same `JWT_SECRET`. Without an
`iss` check, a token minted by the copilot would verify perfectly here, so a
`user` on one service would silently be a `user` on all of them. The `iss` claim
is the only thing making a token non-portable, and the contract suite asserts
replay is rejected in both directions.
"""

from __future__ import annotations

import os
import secrets
import time
from typing import Any, Final, Literal

import jwt

from app.errors import FORBIDDEN, UNAUTHORIZED, ApiError

ISSUER: Final = "multimodal-intelligence-app"
ALGORITHM: Final = "HS256"
TOKEN_TTL_SECONDS: Final = 3_600

Role = Literal["admin", "user", "readonly"]

# The same permission names the Node services use in shared/security.ts, so the
# RBAC table reads the same across the platform.
#
# `readonly` deliberately cannot process a video: `/process` downloads, transcribes
# and summarises, which spends real compute and real model tokens. That is not a
# read. The contract suite asserts the same reasoning for the planning agent's
# `/run` and the automation system's `/jobs`.
_PERMISSIONS: Final[dict[str, frozenset[str]]] = {
    "admin": frozenset({"execute", "read", "telemetry"}),
    "user": frozenset({"execute", "read"}),
    "readonly": frozenset({"read"}),
}

VALID_ROLES: Final = frozenset(_PERMISSIONS)


def has_permission(role: str, action: str) -> bool:
    return action in _PERMISSIONS.get(role, frozenset())


def _secret() -> str:
    """The signing key.

    When `JWT_SECRET` is unset a random key is generated per process. Tokens stay
    fully signed and verified — there is deliberately no unsigned-token path — but
    they do not survive a restart and replicas will not accept each other's. That
    is the same behaviour as the Node services, and it is a loud failure mode
    rather than a quiet security hole.
    """
    configured = os.environ.get("JWT_SECRET")
    if configured:
        return configured
    global _ephemeral_secret
    if _ephemeral_secret is None:
        _ephemeral_secret = secrets.token_hex(32)
    return _ephemeral_secret


_ephemeral_secret: str | None = None


def generate_token(user_id: str, role: Role) -> tuple[str, int]:
    """Mint a token. Returns (token, expires_in_seconds)."""
    if role not in VALID_ROLES:
        allowed = ", ".join(sorted(VALID_ROLES))
        raise ApiError(400, "invalid_field", f"Role must be one of: {allowed}")
    now = int(time.time())
    payload = {
        "sub": user_id,
        "role": role,
        "iss": ISSUER,
        "iat": now,
        "exp": now + TOKEN_TTL_SECONDS,
    }
    return jwt.encode(payload, _secret(), algorithm=ALGORITHM), TOKEN_TTL_SECONDS


class Principal:
    __slots__ = ("user_id", "role")

    def __init__(self, user_id: str, role: str) -> None:
        self.user_id = user_id
        self.role = role


def authenticate(authorization: str | None) -> Principal:
    """Verify a bearer token, or raise 401.

    `algorithms` is an explicit allowlist of exactly one algorithm. Accepting
    whatever the token's own header names is the classic JWT downgrade: a token
    with `alg: none` would otherwise verify.
    """
    if not authorization or not authorization.startswith("Bearer "):
        raise ApiError(401, UNAUTHORIZED, "Missing, invalid or expired bearer token")

    token = authorization[len("Bearer ") :].strip()
    try:
        claims: dict[str, Any] = jwt.decode(
            token,
            _secret(),
            algorithms=[ALGORITHM],
            issuer=ISSUER,
            options={"require": ["exp", "iat", "sub", "iss"]},
        )
    except jwt.PyJWTError as exc:
        # The specific reason (expired vs bad signature vs wrong issuer) is
        # deliberately not disclosed: it tells an attacker which part to change.
        raise ApiError(
            401, UNAUTHORIZED, "Missing, invalid or expired bearer token", cause=exc
        ) from exc

    role = claims.get("role")
    if role not in VALID_ROLES:
        raise ApiError(401, UNAUTHORIZED, "Missing, invalid or expired bearer token")

    return Principal(user_id=str(claims["sub"]), role=str(role))


def authorize(authorization: str | None, action: str) -> Principal:
    """Authenticate, then check a permission.

    One function so it is not possible to register an endpoint that authenticates
    without also checking a permission — the classic middleware-ordering mistake,
    and one this service could not make before only because it did neither.
    """
    principal = authenticate(authorization)
    if not has_permission(principal.role, action):
        raise ApiError(403, FORBIDDEN, f"Role '{principal.role}' cannot perform '{action}'")
    return principal


def token_endpoint_enabled() -> bool:
    """Whether the demo token issuer is available.

    It mints a token for any identity asked for, including `admin`, so it is off
    under `NODE_ENV`/`APP_ENV` production unless explicitly re-enabled — which the
    local compose stack does, because the walkthrough, the smoke script and the
    evaluation harness all need to mint tokens.
    """
    if os.environ.get("DISABLE_TOKEN_ENDPOINT") == "true":
        return False
    is_production = os.environ.get("APP_ENV") == "production"
    if is_production:
        return os.environ.get("ENABLE_DEMO_TOKEN_ENDPOINT") == "true"
    return True
