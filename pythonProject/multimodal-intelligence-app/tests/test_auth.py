"""Authentication, the RBAC table, and issuer binding.

The service had none of this. Every assertion here describes behaviour that did
not exist before, which is why the file is new rather than modified.
"""

from __future__ import annotations

import time

import jwt
import pytest

from app.auth import (
    ALGORITHM,
    ISSUER,
    authenticate,
    authorize,
    generate_token,
    has_permission,
)
from app.errors import ApiError


class TestRbacTable:
    @pytest.mark.parametrize(
        ("role", "action", "allowed"),
        [
            ("admin", "execute", True),
            ("admin", "telemetry", True),
            ("user", "execute", True),
            ("user", "telemetry", False),
            ("readonly", "read", True),
            # The reasoning the other services apply to /run and /jobs: processing
            # a video downloads it, transcribes it and spends model tokens. That is
            # not a read.
            ("readonly", "execute", False),
            ("nonsense", "read", False),
        ],
    )
    def test_permissions(self, role: str, action: str, allowed: bool) -> None:
        assert has_permission(role, action) is allowed


class TestTokenVerification:
    def test_round_trip(self) -> None:
        token, expires_in = generate_token("alice", "admin")
        principal = authenticate(f"Bearer {token}")
        assert principal.user_id == "alice"
        assert principal.role == "admin"
        assert expires_in > 0

    @pytest.mark.parametrize(
        "header",
        [None, "", "alice", "Basic abc", "Bearer ", "Bearer not.a.token"],
    )
    def test_rejects_malformed(self, header: str | None) -> None:
        with pytest.raises(ApiError) as caught:
            authenticate(header)
        assert caught.value.status_code == 401

    def test_rejects_expired(self) -> None:
        expired = jwt.encode(
            {
                "sub": "alice",
                "role": "admin",
                "iss": ISSUER,
                "iat": int(time.time()) - 7_200,
                "exp": int(time.time()) - 3_600,
            },
            "test-secret-do-not-use-outside-tests",
            algorithm=ALGORITHM,
        )
        with pytest.raises(ApiError):
            authenticate(f"Bearer {expired}")

    def test_rejects_foreign_issuer(self) -> None:
        """This is the control that stops cross-service token replay.

        Every service in this deployment signs with the same JWT_SECRET, so a
        token minted by the copilot has a valid signature here. Only the `iss`
        claim makes it non-portable.
        """
        foreign = jwt.encode(
            {
                "sub": "alice",
                "role": "admin",
                "iss": "enterprise-ai-copilot",
                "iat": int(time.time()),
                "exp": int(time.time()) + 3_600,
            },
            "test-secret-do-not-use-outside-tests",
            algorithm=ALGORITHM,
        )
        with pytest.raises(ApiError) as caught:
            authenticate(f"Bearer {foreign}")
        assert caught.value.status_code == 401

    def test_rejects_unsigned_token(self) -> None:
        """`alg: none` must not verify.

        `jwt.decode` is called with an explicit single-algorithm allowlist. Trusting
        the algorithm named in the token's own header is the classic JWT downgrade.
        """
        unsigned = jwt.encode(
            {
                "sub": "alice",
                "role": "admin",
                "iss": ISSUER,
                "iat": int(time.time()),
                "exp": int(time.time()) + 3_600,
            },
            key="",
            algorithm="none",
        )
        with pytest.raises(ApiError):
            authenticate(f"Bearer {unsigned}")

    def test_rejects_unknown_role_in_otherwise_valid_token(self) -> None:
        crafted = jwt.encode(
            {
                "sub": "alice",
                "role": "superadmin",
                "iss": ISSUER,
                "iat": int(time.time()),
                "exp": int(time.time()) + 3_600,
            },
            "test-secret-do-not-use-outside-tests",
            algorithm=ALGORITHM,
        )
        with pytest.raises(ApiError):
            authenticate(f"Bearer {crafted}")


class TestAuthorize:
    def test_allows_permitted_action(self) -> None:
        token, _ = generate_token("alice", "user")
        assert authorize(f"Bearer {token}", "execute").user_id == "alice"

    def test_403_distinguishes_from_401(self) -> None:
        """An authenticated caller lacking a permission is 403, not 401.

        Collapsing the two tells a legitimate user to re-authenticate when the real
        problem is their role.
        """
        token, _ = generate_token("alice", "readonly")
        with pytest.raises(ApiError) as caught:
            authorize(f"Bearer {token}", "execute")
        assert caught.value.status_code == 403
        assert caught.value.code == "forbidden"

    def test_generate_token_rejects_unknown_role(self) -> None:
        with pytest.raises(ApiError):
            generate_token("alice", "superadmin")  # type: ignore[arg-type]
