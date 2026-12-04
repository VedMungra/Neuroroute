"""Provider-neutral types. Adapters are thin: one call in, one Completion out."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from neuroroute.config import ModelConfig

# {"role": "user" | "assistant", "content": str, or a list of text and image_url parts}
Message = dict[str, Any]


@dataclass
class Completion:
    text: str
    model: str
    provider: str
    tokens_in: int
    tokens_out: int
    cost_usd: float
    latency_ms: float
    replayed: bool = False


class ProviderError(Exception):
    """A failed provider call. `retryable` errors are retried before falling back."""

    def __init__(self, message: str, *, provider: str, retryable: bool, status: int | None = None):
        super().__init__(message)
        self.provider = provider
        self.retryable = retryable
        self.status = status


class Provider(Protocol):
    name: str

    async def complete(
        self,
        model: ModelConfig,
        messages: list[Message],
        *,
        system: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> Completion: ...
