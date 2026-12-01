"""Anthropic adapter on the official SDK (Messages API)."""

from __future__ import annotations

import time
from typing import Any

import anthropic

from neuroroute.config import ModelConfig
from neuroroute.providers.base import Completion, Message, ProviderError

_RETRYABLE = (
    anthropic.RateLimitError,
    anthropic.APITimeoutError,
    anthropic.APIConnectionError,
    anthropic.InternalServerError,
)


class AnthropicProvider:
    name = "anthropic"

    def __init__(self, api_key: str, client: anthropic.AsyncAnthropic | None = None):
        # No key and no injected client: fail locally instead of calling the API.
        self.configured = bool(api_key) or client is not None
        self.client = client or anthropic.AsyncAnthropic(
            api_key=api_key or "missing", max_retries=0
        )

    async def complete(
        self,
        model: ModelConfig,
        messages: list[Message],
        *,
        system: str | None = None,
        temperature: float | None = None,  # ignored: Haiku 5.5 rejects non-default sampling
        max_tokens: int | None = None,
    ) -> Completion:
        if not self.configured:
            raise ProviderError("ANTHROPIC_API_KEY is not set", provider=self.name, retryable=False)
        kwargs: dict[str, Any] = {}
        if system:
            kwargs["system"] = system
        if model.effort:
            kwargs["output_config"] = {"effort": model.effort}
        t0 = time.perf_counter()
        try:
            r = await self.client.messages.create(
                model=model.id,
                max_tokens=max_tokens or model.max_tokens,
                messages=messages,
                timeout=model.timeout_s,
                **kwargs,
            )
        except anthropic.AnthropicError as e:
            raise ProviderError(
                f"anthropic: {e}",
                provider=self.name,
                retryable=isinstance(e, _RETRYABLE),
                status=getattr(e, "status_code", None),
            ) from e
        latency = (time.perf_counter() - t0) * 1000
        if r.stop_reason == "refusal":
            raise ProviderError("anthropic: refusal", provider=self.name, retryable=False)
        text = "".join(b.text for b in r.content if b.type == "text")
        ti, to = r.usage.input_tokens, r.usage.output_tokens
        return Completion(text, model.id, self.name, ti, to, model.cost(ti, to), latency)
