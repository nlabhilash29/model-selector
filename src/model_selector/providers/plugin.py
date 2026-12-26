"""First-class provider plugin interface.

A plugin hosts model calls for one place a team runs models. Implement
`complete`, `list_models`, and optionally `decide`, then register the class.
Credentials are read from environment variables or a gitignored providers
config. Plugins must never log or return secret values.
"""

from __future__ import annotations

from typing import Any, Protocol

from model_selector.models import Candidate, ModelOutput, TaskSpec


class ProviderPlugin(Protocol):
    name: str

    def complete(
        self,
        candidate: Candidate,
        task: TaskSpec,
        case_input: Any,
        prompt: str,
    ) -> ModelOutput:
        ...

    def list_models(self) -> list[dict[str, Any]]:
        """Return available models as dicts with at least `id`. No secrets."""
        ...

    def test_connection(self) -> dict[str, Any]:
        """Cheap connectivity check. Must not include credentials in the result."""
        ...


def redact(text: str, secrets: list[str | None]) -> str:
    cleaned = text
    for secret in secrets:
        if secret:
            cleaned = cleaned.replace(secret, "[redacted]")
    return cleaned
