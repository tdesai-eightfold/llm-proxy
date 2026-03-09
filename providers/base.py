"""
Base LLM Proxy Provider.

Subclasses implement provider-specific completion logic.
"""

import secrets
import string
from abc import ABC, abstractmethod
from typing import Any, Dict, Generator, List, Optional, Union

from auth.token import Token
from auth.token_pool import TokenPool


def _random_secret(length: int = 32) -> str:
    """Generate a cryptographically random string of given length."""
    alphabet = string.ascii_letters + string.digits
    return "".join(secrets.choice(alphabet) for _ in range(length))


class BaseLLMProxyProvider(ABC):
    """
    Base class for LLM proxy providers with JWT validation (via Token).
    """

    def __init__(
        self,
        provider_name: str = "oci",
    ):
        self.provider_name = provider_name
        self._token_secret = _random_secret(32)
        self._token_pool = TokenPool()

    def create_token(
        self,
        model: Union[str, List[str]],
        time_limit_seconds: int,
        token_limit: int,
    ) -> str:
        """
        Create a Token, add it to the pool, and return the JWT string.
        Args:
            model: Allowed model or list of models.
            time_limit_seconds: Token validity in seconds.
            token_limit: Max tokens allowed for this token.
        Returns:
            JWT string for Authorization header.
        """
        models = [model] if isinstance(model, str) else list(model)
        rt = Token(
            provider=self.provider_name,
            time_limit_seconds=time_limit_seconds,
            token_limit=token_limit,
            secret=self._token_secret,
            model=models,
        )
        self._token_pool.add(rt)
        return rt.token

    def _extract_total_tokens(self, response: Any) -> int:
        """Extract total_tokens from response. Override if response format differs."""
        usage = getattr(response, "usage", None)
        if usage is None:
            return 0
        if hasattr(usage, "total_tokens"):
            return getattr(usage, "total_tokens", 0) or 0
        if isinstance(usage, dict):
            return usage.get("total_tokens", 0)
        return 0

    def _extract_total_tokens_from_stream(self, chunks: list) -> int:
        """Sum total_tokens from stream chunks. Override if format differs."""
        total = 0
        for chunk in chunks:
            usage = getattr(chunk, "usage", None)
            if usage and hasattr(usage, "total_tokens"):
                total = getattr(usage, "total_tokens", 0) or total
        return total

    def _validate_request(
        self,
        request_token: Optional[str],
        model: str,
    ) -> Optional[Token]:
        """Validate JWT. Returns token object if valid, None if no validation needed, raises on failure."""
        if not self._token_secret:
            return None
        raw = (request_token or "").strip()
        if raw.lower().startswith("bearer "):
            raw = raw[7:].strip()
        if not raw:
            from auth.errors import TokenInvalidError
            raise TokenInvalidError("Missing or invalid Authorization header. Use: Authorization: Bearer <token>")
        token = self._token_pool.get(raw)
        if token is None:
            from auth.errors import TokenInvalidError
            raise TokenInvalidError("JWT validation failed")
        if not token.validate_jwt(
            jwt_string=request_token or "",
            provider=self.provider_name,
            model=model,
            secret=self._token_secret,
        ):
            from auth.errors import TokenInvalidError
            raise TokenInvalidError("JWT validation failed")
        return token

    @abstractmethod
    def _complete(self, completion_kwargs: Dict[str, Any]) -> Any:
        """Provider-specific non-streaming completion. Returns raw response."""
        pass

    @abstractmethod
    def _complete_stream(self, completion_kwargs: Dict[str, Any]) -> Generator[Any, None, None]:
        """Provider-specific streaming completion. Yields raw chunks."""
        pass

    def complete(
        self,
        completion_kwargs: Dict[str, Any],
        request_token: Optional[str] = None,
    ) -> Any:
        """
        Run completion with JWT validation.
        Uses class token_secret for validation.
        """
        model = completion_kwargs.get("model", "oci")
        token: Optional[Token] = self._validate_request(request_token, model)

        resp = self._complete(completion_kwargs)
        if token is not None:
            total = self._extract_total_tokens(resp)
            token.add_usage(total)
        return resp

    def complete_stream(
        self,
        completion_kwargs: Dict[str, Any],
        request_token: Optional[str] = None,
    ) -> Generator[Any, None, None]:
        """
        Run streaming completion with JWT validation.
        Uses class token_secret for validation.
        """
        model = completion_kwargs.get("model", "oci")
        token = self._validate_request(request_token, model)

        chunks = []
        for chunk in self._complete_stream(completion_kwargs):
            chunks.append(chunk)
            yield chunk
        if token is not None:
            total = self._extract_total_tokens_from_stream(chunks)
            token.add_usage(total)
