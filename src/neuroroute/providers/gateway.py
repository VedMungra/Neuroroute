"""The only door to a model. Adds retries with backoff, a circuit breaker per model, fallback
to another model tier (across providers when the tiers use different ones), replay, and a
trace step for every call."""

from __future__ import annotations

from collections.abc import Callable
from contextvars import ContextVar

from tenacity import AsyncRetrying, retry_if_exception, stop_after_attempt, wait_exponential_jitter

from neuroroute.config import DEFAULT_PROFILE, AppConfig
from neuroroute.logs import log
from neuroroute.providers.base import Completion, Message, Provider, ProviderError
from neuroroute.providers.breaker import Breaker, MemoryBreaker
from neuroroute.providers.replay import ReplayCache, request_key
from neuroroute.trace import Step, Trace


class AllProvidersFailed(Exception):
    pass


# The serving profile of the request being answered ("fast", "economy"). The engine sets it per
# request; asyncio copies it into every task the request starts, so no call site passes it.
PROFILE: ContextVar[str] = ContextVar("neuroroute_profile", default=DEFAULT_PROFILE)


def _retryable(e: BaseException) -> bool:
    return isinstance(e, ProviderError) and e.retryable


def is_outage(e: ProviderError) -> bool:
    """A failure that says the model is unhealthy: timeouts, transport errors, 429, 5xx. A
    refusal or a rejected request (4xx, such as an unreadable image) is about that request
    only; counting it would let a few bad requests switch a model off for everyone."""
    return e.retryable or (e.status is not None and e.status >= 500)


class Gateway:
    def __init__(
        self,
        cfg: AppConfig,
        providers: dict[str, Provider],
        breakers: dict[str, Breaker] | None = None,
        breaker_factory: Callable[[str], Breaker] | None = None,
        replay: ReplayCache | None = None,
        attempts: int = 3,
        backoff_initial: float = 0.5,
        blocked_tiers: set[str] | None = None,
        allow_fallback: bool = True,
    ):
        self.cfg = cfg
        self.providers = providers
        bc = cfg.budgets.circuit_breaker
        # One breaker per model ("openrouter:openai/gpt-oss-20b"): one model's trouble must not
        # switch off the others served by the same provider.
        self._new_breaker = breaker_factory or (
            lambda _name: MemoryBreaker(bc.failure_threshold, bc.reset_after_s)
        )
        self.breakers: dict[str, Breaker] = dict(breakers or {})
        for m in cfg.models.models.values():
            self.breaker_for(m)
        self.replay = replay
        self.attempts = attempts
        self.backoff_initial = backoff_initial
        # Chaos testing: calls to these tiers fail as if the provider were down.
        self.blocked_tiers = blocked_tiers or set()
        # The oracle turns this off: a label for "small" must come from the small model, so a
        # failed call is recorded as an error and retried later, not answered by another tier.
        self.allow_fallback = allow_fallback

    def resolve(self, tier: str) -> str:
        """The tier that serves `tier` under the current request's profile."""
        return self.cfg.models.profiles.get(PROFILE.get(), {}).get(tier, tier)

    def model_for(self, tier: str):
        return self.cfg.models.models[self.resolve(tier)]

    @staticmethod
    def breaker_key(model) -> str:
        """One breaker per served endpoint: "openrouter:openai/gpt-oss-20b@groq". The same model
        pinned to another upstream provider gets its own, so one host's outage does not switch
        off the other."""
        key = f"{model.provider}:{model.id}"
        order = (model.extra.get("provider") or {}).get("order") or []
        return f"{key}@{order[0]}" if order else key

    def breaker_for(self, model) -> Breaker:
        key = self.breaker_key(model)
        if key not in self.breakers:
            self.breakers[key] = self._new_breaker(key)
        return self.breakers[key]

    async def _call(
        self, provider: Provider, tier: str, messages, system, temperature, max_tokens
    ) -> Completion:
        model = self.model_for(tier)
        async for attempt in AsyncRetrying(
            stop=stop_after_attempt(self.attempts),
            wait=wait_exponential_jitter(multiplier=self.backoff_initial, max=8),
            retry=retry_if_exception(_retryable),
            reraise=True,
        ):
            with attempt:
                return await provider.complete(
                    model, messages, system=system, temperature=temperature, max_tokens=max_tokens
                )
        raise AssertionError("unreachable")

    async def complete(
        self,
        tier: str,
        messages: list[Message],
        *,
        system: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        sample_idx: int = 0,
        trace: Trace | None = None,
        kind: str = "route",
        name: str = "",
        rung: int = 0,
    ) -> Completion:
        candidates = [tier]
        if self.allow_fallback:
            # The chain in order, skipping any endpoint already tried: with small and large
            # called through OpenRouter, "small_direct" is the same model on Groq's own API,
            # so an OpenRouter outage does not stop answers; with direct calls it is the same
            # endpoint and is skipped.
            seen = {self.breaker_key(self.model_for(tier))}
            for fb in self.cfg.models.fallbacks.get(tier, []):
                key = self.breaker_key(self.model_for(fb))
                if key not in seen:
                    seen.add(key)
                    candidates.append(fb)

        last: Exception | None = None
        profile = PROFILE.get()
        shown = None if profile == DEFAULT_PROFILE else profile
        for i, t in enumerate(candidates):
            model = self.model_for(t)
            if t in self.blocked_tiers:
                last = ProviderError(
                    f"{t} blocked (chaos test)", provider=model.provider, retryable=False
                )
                self._fallback_step(trace, t, model.provider, "blocked (chaos test)", rung)
                continue
            key = None
            if self.replay is not None:
                # Another profile serves the same model id elsewhere: keep its answers apart.
                rid = model.id if shown is None else f"{model.id}@{profile}"
                key = request_key(rid, system, messages, temperature, sample_idx)
                hit = self.replay.get(key)
                if hit is not None:
                    self._record(trace, hit, kind, name, rung, t, tier if i else None, shown)
                    return hit

            provider = self.providers[model.provider]
            breaker = self.breaker_for(model)
            if not await breaker.allow():
                last = ProviderError(
                    f"{model.provider} circuit open", provider=model.provider, retryable=False
                )
                self._fallback_step(trace, t, model.provider, "circuit open", rung)
                continue
            try:
                c = await self._call(provider, t, messages, system, temperature, max_tokens)
            except ProviderError as e:
                if is_outage(e):
                    await breaker.record_failure()
                last = e
                log.warning("provider_failed", tier=t, provider=model.provider, error=str(e))
                self._fallback_step(trace, t, model.provider, str(e)[:200], rung)
                continue
            await breaker.record_success()
            if self.replay is not None and key is not None:
                self.replay.put(key, c)
            self._record(trace, c, kind, name, rung, t, tier if i else None, shown)
            return c
        raise AllProvidersFailed(f"every provider failed for tier {tier}: {last}")

    def _record(self, trace, c: Completion, kind, name, rung, tier, fallback_from, profile) -> None:
        if trace is None:
            return
        detail = {"tier": tier}  # the tier the plan asked for, whatever endpoint served it
        if profile:
            detail["profile"] = profile
            upstream = (self.model_for(tier).extra.get("provider") or {}).get("order") or []
            if upstream:
                detail["upstream"] = upstream[0]
        if fallback_from:
            detail["fallback_from"] = fallback_from
        if c.replayed:
            detail["replayed"] = True
        trace.add(
            Step(
                kind=kind,
                name=name or tier,
                model=c.model,
                provider=c.provider,
                tokens_in=c.tokens_in,
                tokens_out=c.tokens_out,
                cost_usd=c.cost_usd,
                latency_ms=c.latency_ms,
                rung=rung,
                detail=detail,
            )
        )

    @staticmethod
    def _fallback_step(trace, tier, provider, reason, rung) -> None:
        if trace is not None:
            trace.add(
                Step(
                    kind="fallback",
                    name=f"{tier} unavailable",
                    provider=provider,
                    rung=rung,
                    detail={"reason": reason},
                )
            )
