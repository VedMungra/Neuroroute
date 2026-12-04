"""One request, start to finish (the SNH-AI-02 stages in brackets):

audio -> transcript [input] -> load check -> cache -> router [complexity estimator]
-> route + escalation ladder [model/tool graph] -> answer [execution]
-> confidence check -> escalate or stop (within budget) [escalation/termination]
-> trace saved.
"""

from __future__ import annotations

import asyncio
import contextlib
from dataclasses import asdict, dataclass, field
from typing import Any

from neuroroute.budget import DailySpend, RequestBudget, TokenBucket
from neuroroute.cache import NoCache, ResponseCache
from neuroroute.checks import answer_problem, heard_nothing
from neuroroute.confidence import Confidence, ConfidenceScorer
from neuroroute.config import AppConfig
from neuroroute.db.models import StepRow, TraceRow
from neuroroute.db.store import NullStore, Store
from neuroroute.escalation import ladder
from neuroroute.logs import log
from neuroroute.providers.gateway import AllProvidersFailed
from neuroroute.providers.groq_provider import GroqProvider
from neuroroute.router.model import Router
from neuroroute.router.policy import choose_route
from neuroroute.routes import Attempt, Executor, Plan, plan_for_route
from neuroroute.trace import Step, Trace

# What the router's estimate says about a question, before anything runs:
#   easy      - the small model alone (or with the calculator) is predicted to succeed
#   moderate  - a confident route needs retrieval, web search or the large model
#   high-risk - no route reaches tau, so the full confidence check runs
COMPLEXITY = ("easy", "moderate", "high-risk")


class RateLimited(Exception):
    pass


class BadRequest(Exception):
    pass


@dataclass
class AnswerResult:
    trace_id: str
    query: str
    answer: str
    mode: str
    route: str | None
    final_route: str | None
    confidence: float | None
    low_confidence: bool
    escalations: int
    cost_usd: float
    latency_ms: float
    reason: str
    cached: bool = False
    fallback: bool = False
    used_large: bool = False
    transcript: str | None = None
    router_probs: dict[str, float] | None = None
    sources: list[dict] = field(default_factory=list)
    steps: list[dict] = field(default_factory=list)
    complexity: str | None = None  # one of COMPLEXITY; None outside auto mode
    plan: list[str] = field(default_factory=list)  # rung 0 first, then the escalation ladder

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class Engine:
    def __init__(
        self,
        cfg: AppConfig,
        executor: Executor,
        scorer: ConfidenceScorer,
        router: Router,
        *,
        cache: ResponseCache | None = None,
        bucket: TokenBucket | None = None,
        store: Store | None = None,
        audio: GroqProvider | None = None,
        tau: float | None = None,
        escalate: bool = True,
        daily: DailySpend | None = None,
        daily_max_usd: float | None = None,
    ):
        self.cfg = cfg
        # Daily spending cap for a public deployment: once today's spend reaches it, only
        # cached answers are served. Concurrent requests can overshoot it by at most one
        # per-request cap each.
        self.daily = daily
        self.daily_max_usd = daily_max_usd
        # escalate=False: router only (one sample, no confidence check). Used for the kNN
        # router baseline and the no-escalation ablation.
        self.escalate = escalate
        self.executor = executor
        self.scorer = scorer
        self.router = router
        self.cache = cache or NoCache()
        self.bucket = bucket
        self.store = store or NullStore()
        self.audio = audio
        self.tau = cfg.routing.router.tau if tau is None else tau

    @property
    def modes(self) -> list[str]:
        return ["auto", "fixed", *self.cfg.route_names]

    async def _check_daily(self) -> None:
        if self.daily is None or self.daily_max_usd is None:
            return
        if await self.daily.spent() >= self.daily_max_usd:
            raise RateLimited(
                f"this demo's daily budget (${self.daily_max_usd:.2f}) is used up; "
                "it resets at 00:00 UTC. Cached answers still work."
            )

    async def _spend(self, usd: float) -> None:
        if self.daily is not None and usd > 0:
            await self.daily.add(usd)

    async def answer(
        self,
        query: str | None = None,
        mode: str = "auto",
        audio: bytes | None = None,
        filename: str = "audio.webm",
    ) -> AnswerResult:
        if mode not in self.modes:
            raise BadRequest(f"mode must be one of {self.modes}")
        if not query and not audio:
            raise BadRequest("send a query or an audio file")
        trace = Trace(query=query or "", mode=mode)
        transcript = None

        if self.bucket is not None and not await self.bucket.acquire():
            raise RateLimited("too many requests; try again shortly")

        if audio:
            if self.audio is None:
                raise BadRequest("audio input is not configured")
            await self._check_daily()
            text, cost = await self.audio.transcribe(audio, filename, self.cfg.models.audio)
            trace.add(
                Step(
                    kind="transcribe",
                    name="whisper",
                    model=self.cfg.models.audio.id,
                    provider="groq",
                    cost_usd=cost,
                    latency_ms=trace.elapsed_ms,
                )
            )
            transcript = text
            if not query and heard_nothing(text):
                # Silence or noise: answering "Thank you." would only spend money.
                await self._spend(trace.cost_usd)
                heard = text.strip()[:60]
                raise BadRequest(
                    "No question heard in the recording"
                    + (f' (it sounded like "{heard}")' if heard else "")
                    + ". Try again, a little closer to the microphone."
                )
            query = f"{query}\n{text}".strip() if query else text
            trace.query = query

        cached = await self.cache.get(query, mode)
        if cached is not None:
            trace.add(Step(kind="cache", name="response cache hit"))
            res = AnswerResult(
                **{
                    **cached,
                    "trace_id": trace.id,
                    "cached": True,
                    "cost_usd": trace.cost_usd,
                    "latency_ms": trace.elapsed_ms,
                    "escalations": 0,
                    "transcript": transcript,
                    "reason": "response cache hit",
                    "used_large": False,
                    "steps": [s.to_dict() for s in trace.steps],
                }
            )
            await self._save(res, trace, audio is not None)
            await self._spend(trace.cost_usd)
            return res

        await self._check_daily()
        try:
            res = await self._route_and_answer(query, mode, trace, audio is not None)
        except AllProvidersFailed as e:
            await self._spend(trace.cost_usd)
            log.error("all_providers_failed", trace_id=trace.id, error=str(e))
            res = self._result(
                trace,
                query,
                mode,
                None,
                None,
                None,
                None,
                0,
                "every provider failed",
                low=True,
                status="error",
            )
            res.answer = ""
            await self._save(res, trace, audio is not None, status="error")
            raise
        res.transcript = transcript
        await self._spend(trace.cost_usd)
        await self._save(res, trace, audio is not None)
        if not res.low_confidence and res.answer:
            await self.cache.set(
                query,
                mode,
                {
                    k: v
                    for k, v in res.to_dict().items()
                    if k
                    in (
                        "query",
                        "answer",
                        "mode",
                        "route",
                        "final_route",
                        "confidence",
                        "low_confidence",
                        "fallback",
                        "router_probs",
                        "sources",
                        "complexity",
                        "plan",
                    )
                },
            )
        return res

    def _complexity(self, route: str, p: float) -> str:
        if p < self.tau:
            return "high-risk"
        spec = self.cfg.routing.routes[route]
        return "easy" if spec.tier == "small" and spec.tool in ("none", "math") else "moderate"

    async def _route_and_answer(
        self, query: str, mode: str, trace: Trace, is_audio: bool
    ) -> AnswerResult:
        conf_cfg = self.cfg.routing.confidence
        if mode != "auto":
            route = self.cfg.routing.fixed_route if mode == "fixed" else mode
            plan = plan_for_route(self.cfg, route)
            why = "fixed pipeline" if mode == "fixed" else f"forced route '{route}'"
            trace.add(
                Step(
                    kind="route",
                    name="decision",
                    detail={"route": route, "reason": why, "plan": [route]},
                )
            )
            attempt = await self.executor.run(plan, query, trace, rung=0, samples=1)
            return self._result(
                trace, query, mode, route, route, None, attempt, 0, why, plan=[route]
            )

        # Complexity estimator: the router predicts each route's chance of success.
        probs = await self.router.predict(query, is_audio)
        route, why = choose_route(probs, self.cfg.route_names, self.tau)
        p = probs.get(route, 0.0)
        # Model/tool graph: the chosen route, then the rungs it escalates to if unsure.
        rungs = ladder(self.cfg, route) if self.escalate else [plan_for_route(self.cfg, route)]
        extra: dict[str, Any] = {
            "complexity": self._complexity(route, p),
            "plan": [r.name for r in rungs],
        }
        trace.add(
            Step(
                kind="route",
                name="decision",
                detail={"route": route, "reason": why, "probs": probs, "tau": self.tau, **extra},
            )
        )
        if not self.escalate:
            attempt = await self.executor.run(rungs[0], query, trace)
            return self._result(
                trace, query, "auto", route, route, None, attempt, 0, why, probs=probs, **extra
            )

        budget = RequestBudget(
            self.cfg.budgets.per_request.max_usd, self.cfg.budgets.per_request.max_ms
        )
        # Confident router: one answer, no sampling or verifier. Those cost extra samples, a
        # verifier call and sometimes escalation, and paid off only when the router was
        # unsure. The answer still gets a free check: a non-answer escalates.
        if conf_cfg.skip_above is not None and p >= conf_cfg.skip_above:
            attempt = await self.executor.run(rungs[0], query, trace, rung=0, samples=1)
            problem = answer_problem(query, attempt.answer)
            trace.add(
                Step(
                    kind="confidence",
                    name=route,
                    detail={
                        "skipped": True,
                        "router_p": round(p, 3),
                        "skip_above": conf_cfg.skip_above,
                        "answer_check": problem or "ok",
                    },
                )
            )
            skipped = f"checks skipped (router p {p:.2f} ≥ {conf_cfg.skip_above:.2f})"
            if problem is None:
                reason = f"{why}; {skipped}, answer check passed"
                return self._result(
                    trace, query, "auto", route, route, p, attempt, 0, reason, probs=probs, **extra
                )
            failed = Confidence(raw=0.0, calibrated=0.0, agreement=None, verifier=None, router_p=p)
            return await self._climb(
                query,
                route,
                rungs,
                probs,
                trace,
                f"{why}; {skipped}, answer check failed ({problem})",
                budget,
                extra,
                start=1,
                best=(attempt, failed),
                note=f"answer check failed: {problem}",
            )
        return await self._climb(query, route, rungs, probs, trace, why, budget, extra)

    async def _climb(
        self,
        query: str,
        route: str,
        rungs: list[Plan],
        probs: dict[str, float],
        trace: Trace,
        why: str,
        budget: RequestBudget,
        extra: dict[str, Any],
        *,
        start: int = 0,
        best: tuple[Attempt, Confidence] | None = None,
        note: str | None = None,
    ) -> AnswerResult:
        """Confidence check and escalation: answer, score, and climb the ladder until an
        answer reaches `accept`, the budget runs out, or the ladder ends. The per-request cost
        cap counts model calls only; tool fees are tracked in the trace but do not block an
        escalation. Escalations (rungs above 0) are cut off at the latency cap."""
        conf_cfg = self.cfg.routing.confidence
        escalations = 0
        stop_reason = why
        for rung, plan in enumerate(rungs):
            if rung < start:
                continue
            samples = conf_cfg.samples.get(plan.tier, 1)
            if rung > 0:
                ok, msg = budget.allows(
                    trace.model_cost_usd, self.executor.estimate_cost(plan, samples)
                )
                if not ok:
                    trace.add(Step(kind="budget", name="stop", rung=rung, detail={"reason": msg}))
                    stop_reason = f"{why}; escalation stopped by {msg}"
                    break
                escalations += 1
                detail: dict[str, Any] = {
                    "from_confidence": round(best[1].calibrated, 3) if best else None,
                    "accept": conf_cfg.accept,
                }
                if note and escalations == 1:
                    detail["reason"] = note
                trace.add(Step(kind="escalate", name=plan.name, rung=rung, detail=detail))
            deadline = (
                asyncio.timeout(budget.remaining_ms() / 1000)
                if rung > 0
                else contextlib.nullcontext()
            )
            try:
                async with deadline:
                    attempt = await self.executor.run(
                        plan, query, trace, rung=rung, samples=samples
                    )
                    conf = await self.scorer.score(
                        query, attempt, probs.get(plan.name) if rung == 0 else None, trace
                    )
            except AllProvidersFailed:
                if best is None and rung == len(rungs) - 1:
                    raise
                continue
            except TimeoutError:
                if not isinstance(deadline, asyncio.Timeout) or not deadline.expired():
                    raise
                msg = f"latency cap: {budget.max_ms:.0f} ms reached during rung {rung}"
                trace.add(Step(kind="budget", name="stop", rung=rung, detail={"reason": msg}))
                stop_reason = f"{why}; escalation stopped by {msg}"
                break
            trace.add(
                Step(
                    kind="confidence",
                    name=plan.name,
                    rung=rung,
                    detail={
                        "raw": round(conf.raw, 3),
                        "calibrated": round(conf.calibrated, 3),
                        "agreement": conf.agreement,
                        "verifier": conf.verifier,
                        "router_p": conf.router_p,
                    },
                )
            )
            if best is None or conf.calibrated > best[1].calibrated:
                best = (attempt, conf)
            if conf.calibrated >= conf_cfg.accept:
                stop_reason = (
                    why if rung == 0 else (f"{why}; accepted at rung {rung} ({plan.name})")
                )
                break
        else:
            stop_reason = f"{why}; ladder exhausted below accept={conf_cfg.accept}"

        if best is None:
            raise AllProvidersFailed("no rung produced an answer")
        attempt, conf = best
        low = conf.calibrated < conf_cfg.accept
        return self._result(
            trace,
            query,
            "auto",
            route,
            attempt.plan.name,
            conf.calibrated,
            attempt,
            escalations,
            stop_reason,
            low=low,
            probs=probs,
            **extra,
        )

    def _result(
        self,
        trace: Trace,
        query,
        mode,
        route,
        final_route,
        confidence,
        attempt: Attempt | None,
        escalations: int,
        reason: str,
        *,
        low: bool = False,
        probs=None,
        status: str = "ok",
        complexity: str | None = None,
        plan: list[str] | None = None,
    ) -> AnswerResult:
        steps = [s.to_dict() for s in trace.steps]
        used_large = any(
            s["kind"] in ("route", "sample") and s["detail"].get("tier") in ("large", "top")
            for s in steps
        )
        return AnswerResult(
            trace_id=trace.id,
            query=query,
            answer=attempt.answer if attempt else "",
            mode=mode,
            route=route,
            final_route=final_route,
            confidence=confidence,
            low_confidence=low,
            escalations=escalations,
            cost_usd=trace.cost_usd,
            latency_ms=trace.elapsed_ms,
            reason=reason,
            fallback=any(s["kind"] == "fallback" for s in steps),
            used_large=used_large,
            router_probs=probs,
            sources=attempt.sources if attempt else [],
            steps=steps,
            complexity=complexity,
            plan=plan or [],
        )

    def baseline_cost(self) -> float:
        est = self.cfg.budgets.fixed_pipeline_estimate
        large = self.cfg.models.models[self.cfg.routing.routes[self.cfg.routing.fixed_route].tier]
        return large.cost(est.tokens_in, est.tokens_out)

    async def _save(
        self, res: AnswerResult, trace: Trace, is_audio: bool, status: str = "ok"
    ) -> None:
        res.latency_ms = trace.elapsed_ms
        res.steps = [s.to_dict() for s in trace.steps]
        row = TraceRow(
            id=res.trace_id,
            query=res.query or "",
            input_kind="audio" if is_audio else "text",
            mode=res.mode,
            route=res.route,
            final_route=res.final_route,
            answer=res.answer,
            confidence=res.confidence,
            low_confidence=res.low_confidence,
            reason=res.reason,
            escalations=res.escalations,
            cached=res.cached,
            fallback=res.fallback,
            used_large=res.used_large,
            cost_usd=res.cost_usd,
            baseline_cost_usd=self.baseline_cost(),
            latency_ms=res.latency_ms,
            status=status,
            router_probs=res.router_probs,
            sources=res.sources,
            steps=[
                StepRow(
                    idx=i,
                    kind=s.kind,
                    name=s.name[:64],
                    model=s.model,
                    provider=s.provider,
                    rung=s.rung,
                    tokens_in=s.tokens_in,
                    tokens_out=s.tokens_out,
                    cost_usd=s.cost_usd,
                    latency_ms=s.latency_ms,
                    detail=s.detail,
                )
                for i, s in enumerate(trace.steps)
            ],
        )
        try:
            await self.store.save(row)
        except Exception as e:  # a trace write must never fail the user's request
            log.error("trace_save_failed", trace_id=res.trace_id, error=str(e))
