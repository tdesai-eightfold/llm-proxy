"""
Token pool - store of Token objects keyed by token string.
"""

from typing import Dict, Optional

from auth.token import Token


class TokenPool:
    """
    Store of Token objects. Internal map: token string -> Token.
    add, get, remove only.
    """

    def __init__(self) -> None:
        self._store: Dict[str, Token] = {}

    def add(self, token_obj: Token) -> None:
        """Store a Token with its token string as key."""
        key = token_obj.token if isinstance(token_obj.token, str) else token_obj.token.decode("utf-8")
        self._store[key] = token_obj

    def get(self, token_string: str) -> Optional[Token]:
        """Retrieve Token by token string. Strips Bearer prefix if present."""
        raw = token_string.strip()
        if raw.lower().startswith("bearer "):
            raw = raw[7:].strip()
        return self._store.get(raw)

    def remove(self, token_string: str) -> None:
        """Remove Token by token string."""
        raw = token_string.strip()
        if raw.lower().startswith("bearer "):
            raw = raw[7:].strip()
        self._store.pop(raw, None)
