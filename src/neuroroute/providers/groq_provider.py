"""Groq adapter on the official SDK: chat completions and Whisper transcription."""

from __future__ import annotations

import time

import groq

from neuroroute.config import AudioConfig, ModelConfig
from neuroroute.providers.base import Completion, Message, ProviderError

_RETRYABLE = (
    groq.RateLimitError,
    groq.APITimeoutError,
    groq.APIConnectionError,
    groq.InternalServerError,
)


def _wrap(e: Exception) -> ProviderError:
    status = getattr(e, "status_code", None)
    return ProviderError(
        f"groq: {e}", provider="groq", retryable=isinstance(e, _RETRYABLE), status=status
    )


class GroqProvider:
    name = "groq"

    def __init__(self, api_key: str, client: groq.AsyncGroq | None = None):
        # No key and no injected client: fail locally instead of calling the API.
        self.configured = bool(api_key) or client is not None
        # Retries are done by the gateway (tenacity), so the SDK's own are off.
        self.client = client or groq.AsyncGroq(api_key=api_key or "missing", max_retries=0)

    async def complete(
        self,
        model: ModelConfig,
        messages: list[Message],
        *,
        system: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> Completion:
        if not self.configured:
            raise ProviderError("GROQ_API_KEY is not set", provider=self.name, retryable=False)
        msgs: list[dict[str, str]] = [{"role": "system", "content": system}] if system else []
        msgs += messages
        kwargs = dict(model.extra)
        if temperature is not None:
            kwargs["temperature"] = temperature
        t0 = time.perf_counter()
        try:
            r = await self.client.chat.completions.create(
                model=model.id,
                messages=msgs,
                max_completion_tokens=max_tokens or model.max_tokens,
                timeout=model.timeout_s,
                **kwargs,
            )
        except groq.GroqError as e:
            raise _wrap(e) from e
        latency = (time.perf_counter() - t0) * 1000
        text = r.choices[0].message.content or ""
        ti = r.usage.prompt_tokens if r.usage else 0
        to = r.usage.completion_tokens if r.usage else 0
        return Completion(text, model.id, self.name, ti, to, model.cost(ti, to), latency)

    async def transcribe(self, audio: bytes, filename: str, cfg: AudioConfig) -> tuple[str, float]:
        """Returns (transcript, cost in USD)."""
        if not self.configured:
            raise ProviderError("GROQ_API_KEY is not set", provider=self.name, retryable=False)
        try:
            r = await self.client.audio.transcriptions.create(
                file=(filename, audio), model=cfg.id, response_format="verbose_json"
            )
        except groq.GroqError as e:
            raise _wrap(e) from e
        duration_s = float(getattr(r, "duration", 0) or 0)
        # Groq bills a 10-second minimum per request.
        cost = max(duration_s, 10.0) / 3600 * cfg.price_per_hour
        return r.text.strip(), cost
