"""LLM Proxy error classes."""


class TokenLimitExceededError(Exception):
    """Raised when total token usage exceeds the configured limit."""

    def __init__(self, used: int, limit: int):
        self.used = used
        self.limit = limit
        super().__init__(f"Token limit exceeded: used={used}, limit={limit}")


class TokenExpiredError(Exception):
    """Raised when the API token has expired."""

    pass


class TokenInvalidError(Exception):
    """Raised when the JWT is invalid (bad signature, malformed, etc.)."""

    pass
