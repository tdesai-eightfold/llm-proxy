"""
Oracle OCI implementation of the LLM Proxy Provider.

Uses LiteLLM with OCI SDK signer for authentication.
"""

from typing import Any, Dict, Generator

from litellm import completion
from oci.config import from_file
from oci.signer import Signer

from providers.base import BaseLLMProxyProvider


class OracleOCIProvider(BaseLLMProxyProvider):
    """Oracle OCI LLM proxy using LiteLLM and OCI SDK."""

    def __init__(
        self,
        config_profile: str = "DEFAULT",
        config_file: str = "~/.oci/config",
        compartment_id: str = "",
    ):
        super().__init__()
        self.config = from_file(config_file, config_profile)
        self.signer = Signer(
            tenancy=self.config["tenancy"],
            user=self.config["user"],
            fingerprint=self.config["fingerprint"],
            private_key_file_location=self.config["key_file"],
            pass_phrase=self.config.get("pass_phrase"),
        )
        self.region = self.config["region"]
        self.compartment_id = compartment_id or self.config.get("compartment_id", "")

    def _build_oci_kwargs(self, completion_kwargs: Dict[str, Any]) -> Dict[str, Any]:
        """Add OCI-specific parameters to completion kwargs."""
        kwargs = dict(completion_kwargs)
        kwargs["oci_signer"] = self.signer
        kwargs["oci_region"] = self.region
        kwargs["oci_compartment_id"] = self.compartment_id
        return kwargs

    def _complete(self, completion_kwargs: Dict[str, Any]) -> Any:
        """Run OCI completion via LiteLLM (non-streaming)."""
        kwargs = self._build_oci_kwargs(completion_kwargs)
        return completion(**kwargs)

    def _complete_stream(self, completion_kwargs: Dict[str, Any]) -> Generator[Any, None, None]:
        """Run OCI completion via LiteLLM (streaming)."""
        kwargs = self._build_oci_kwargs(completion_kwargs)
        kwargs["stream"] = True
        stream = completion(**kwargs)
        for chunk in stream:
            yield chunk
