"""OpenRouter adapter: the second provider beside Groq. Plain httpx against OpenRouter's
OpenAI-compatible chat API, so no extra SDK is needed."""

from __future__ import annotations

import time
from typing import Any

import httpx

from neuroroute.config import ModelConfig
from neuroroute.providers.base import Completion, Message, ProviderError

API_URL = "https://openrouter.ai/api/v1/chat/completions"
_RETRYABLE_STATUS = {408, 409, 429, 500, 502, 503, 504}


class OpenRouterProvider:
    name = "openrouter"

    def __init__(self, api_key: str, client: httpx.AsyncClient | None = None):
        # No key and no injected client: fail locally instead of calling the API.
        self.configured = bool(api_key) or client is not None
        self.api_key = api_key
        self.client = client or httpx.AsyncClient()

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
            raise ProviderError(
                "OPENROUTER_API_KEY is not set", provider=self.name, retryable=False
            )
        msgs: list[dict[str, str]] = [{"role": "system", "content": system}] if system else []
        msgs += messages
        body: dict[str, Any] = {
            "model": model.id,
            "messages": msgs,
            "max_tokens": max_tokens or model.max_tokens,
            "usage": {"include": True},  # ask OpenRouter for the billed cost
            **model.extra,
        }
        if model.effort:
            body["reasoning"] = {"effort": model.effort}
        # Claude models reject non-default sampling; only send temperature where allowed.
        if temperature is not None and not model.id.startswith("anthropic/"):
            body["temperature"] = temperature

        t0 = time.perf_counter()
        try:
            r = await self.client.post(
                API_URL,
                json=body,
                headers={"Authorization": f"Bearer {self.api_key}", "X-Title": "NeuroRoute"},
                timeout=model.timeout_s,
            )
        except (httpx.TimeoutException, httpx.TransportError) as e:
            raise ProviderError(f"openrouter: {e!r}", provider=self.name, retryable=True) from e
        latency = (time.perf_counter() - t0) * 1000

        if r.status_code != 200:
            raise ProviderError(
                f"openrouter: HTTP {r.status_code} {_error_message(r)}",
                provider=self.name,
                retryable=r.status_code in _RETRYABLE_STATUS,
                status=r.status_code,
            )
        data = r.json()
        # OpenRouter can return 200 with an error object when the upstream model fails.
        if "error" in data:
            raise ProviderError(
                f"openrouter: {data['error'].get('message', data['error'])}",
                provider=self.name,
                retryable=True,
            )
        choice = data["choices"][0]
        if choice.get("finish_reason") == "refusal" or choice.get("native_finish_reason") == (
            "refusal"
        ):
            raise ProviderError("openrouter: refusal", provider=self.name, retryable=False)
        text = choice["message"].get("content") or ""
        usage = data.get("usage") or {}
        ti, to = int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0))
        cost = usage.get("cost")
        cost = float(cost) if cost is not None else model.cost(ti, to)
        return Completion(text, model.id, self.name, ti, to, cost, latency)


def _error_message(r: httpx.Response) -> str:
    try:
        err = r.json().get("error", {})
        return str(err.get("message", err))[:300]
    except ValueError:
        return r.text[:300]
