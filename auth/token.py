"""
Token - creates JWT and validates incoming tokens.
"""

import secrets
import time
from typing import List, Optional

try:
    import jwt
    from jwt import ExpiredSignatureError, InvalidTokenError

    _JWT_AVAILABLE = True
except ImportError:
    _JWT_AVAILABLE = False
    jwt = None  # type: ignore
    ExpiredSignatureError = Exception  # type: ignore
    InvalidTokenError = Exception  # type: ignore

from auth.errors import TokenInvalidError


def _normalize_jwt_string(s: str) -> str:
    """Strip and remove Bearer prefix."""
    raw = s.strip()
    if raw.lower().startswith("bearer "):
        raw = raw[7:].strip()
    return raw


class Token:
    """
    Creates JWT (provider, time limit, token limit, model) and validates incoming tokens.
    Tracks usage internally via current_usage and add_usage().
    """

    def __init__(
        self,
        provider: str,
        time_limit_seconds: int,
        token_limit: int,
        secret: str,
        model: Optional[List[str]] = None,
    ):
        """
        Args:
            provider: Provider identifier (subject in JWT).
            time_limit_seconds: JWT expiry in seconds from creation.
            token_limit: Max tokens allowed (in JWT claim).
            secret: Secret for signing the JWT.
            model: Allowed models list (in JWT claim).
        """
        model = model or []
        if not _JWT_AVAILABLE:
            raise TokenInvalidError("PyJWT is required. Install with: pip install PyJWT")
        now = int(time.time())
        payload = {
            "sub": provider,
            "exp": now + time_limit_seconds,
            "iat": now,
            "token_limit": token_limit,
            "model": model,
            "randomness": secrets.randbelow(10**32 - 10**31) + 10**31,
        }
        encoded = jwt.encode(payload, secret, algorithm="HS256")
        self.token = encoded.decode("utf-8") if isinstance(encoded, bytes) else encoded
        self.provider = provider
        self.time_limit_seconds = time_limit_seconds
        self.token_limit = token_limit
        self.secret = secret
        self.model = model
        self.current_usage: int = 0

    def add_usage(self, amount: int) -> None:
        """Update internal usage counter."""
        self.current_usage += amount

    def validate_jwt(
        self,
        jwt_string: str,
        provider: str,
        model: str,
        secret: str,
    ) -> bool:
        """
        Decode JWT, match provider, check model in list, time check, token limit.
        Uses self.current_usage for token limit check.
        Returns True if valid, False otherwise.
        """
        if not secret:
            return False
        if not jwt_string or not jwt_string.strip():
            return False
        if not _JWT_AVAILABLE:
            return False
        raw = _normalize_jwt_string(jwt_string)
        if raw != self.token:
            return False
        try:
            payload = jwt.decode(
                raw,
                secret,
                algorithms=["HS256"],
                options={"verify_exp": True, "verify_signature": True},
            )
        except ExpiredSignatureError:
            return False
        except InvalidTokenError:
            return False
        if payload.get("sub") != provider:
            return False
        allowed_models = payload.get("model") or []
        if allowed_models and model not in allowed_models:
            return False
        token_limit = payload.get("token_limit")
        if token_limit is not None and self.current_usage >= token_limit:
            return False
        return True

    @classmethod
    def create(
        cls,
        provider: str,
        time_limit_seconds: int,
        token_limit: int,
        secret: str,
        model: Optional[List[str]] = None,
    ) -> str:
        """Create JWT and return the token string."""
        rt = cls(provider=provider, time_limit_seconds=time_limit_seconds, token_limit=token_limit, secret=secret, model=model)
        return rt.token
