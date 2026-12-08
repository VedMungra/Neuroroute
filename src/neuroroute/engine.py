"""One request, start to finish (the SNH-AI-02 stages in brackets):

audio -> transcript [input] -> load check -> cache -> router [complexity estimator]
-> route + escalation ladder [model/tool graph] -> answer [execution]
-> confidence check -> escalate or stop (within budget) [escalation/termination]
-> trace saved.
"""

from __future__ import annotations

import asyncio
import contextlib
import time
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field
from typing import Any

from neuroroute.answers import parse_answer
from neuroroute.budget import DailySpend, RequestBudget, TokenBucket
from neuroroute.cache import NoCache, ResponseCache
from neuroroute.checks import answer_problem, heard_nothing
from neuroroute.confidence import Confidence, ConfidenceScorer
from neuroroute.config import DEFAULT_PROFILE, AppConfig
from neuroroute.db.models import StepRow, TraceRow
from neuroroute.db.store import NullStore, Store
from neuroroute.escalation import ladder
from neuroroute.logs import log
from neuroroute.providers.gateway import PROFILE, AllProvidersFailed
from neuroroute.providers.groq_provider import GroqProvider
from neuroroute.risk import detect_risk
from neuroroute.router.model import Router
from neuroroute.router.policy import choose_route, is_small_talk
from neuroroute.router.similar import SimilarQuestions
from neuroroute.routes import WEB_ALLOWED, Attempt, Executor, Plan, plan_for_route
from neuroroute.semantic_cache import SemanticIndex
from neuroroute.tools.pdf import (
    DEFAULT_PDF_QUESTION,
    PdfError,
    extract_pages,
    select_passages,
)
from neuroroute.tools.vision import DEFAULT_QUESTION, SYSTEM_VISION, image_digest, vision_message
from neuroroute.trace import Step, Trace

# What the router's estimate says about a question, before anything runs:
#   easy      - the small model alone (or with the calculator) is predicted to succeed
#   moderate  - a confident route needs retrieval, web search or the large model
#   high-risk - no route reaches tau, so the full confidence check runs
#   vision    - an image is attached, so the vision route runs (the router scores text only)
COMPLEXITY = ("easy", "moderate", "high-risk", "vision")


# The accuracy dial: this request's level when it is not the default one (None: tau).
LEVEL: ContextVar[str | None] = ContextVar("accuracy_level", default=None)


def _profile_detail() -> dict[str, str]:
    """The serving profile and accuracy level for a route decision step; nothing for the
    default ones."""
    p, level = PROFILE.get(), LEVEL.get()
    return {
        **({} if p == DEFAULT_PROFILE else {"profile": p}),
        **({"accuracy": level} if level else {}),
    }


# What a cached answer keeps: enough to show it again, nothing about the request that made it.
CACHED_FIELDS = (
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
    "similar",
)


def _age(seconds: float) -> str:
    """'5 minutes ago', '3 hours ago', '2 days ago'."""
    for unit, size in (("day", 86400), ("hour", 3600), ("minute", 60)):
        if seconds >= size:
            n = int(seconds // size)
            return f"{n} {unit}{'' if n == 1 else 's'} ago"
    return "just now"


def _money(usd: float) -> str:
    """$0.50, or $0.0005 for amounts under a cent (not "$0.00")."""
    return f"${usd:.2f}" if usd >= 0.01 else f"${usd:.2g}"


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
    profile: str = DEFAULT_PROFILE  # serving profile (models.yaml `profiles`)
    risk: str | None = None  # high-stakes domain of a personal-advice request (risk.py)
    accuracy: str = "balanced"  # the accuracy dial's level (routing.yaml router.levels)
    # The practice questions closest to this one and the routes that answered each correctly
    # (router/similar.py): what the router learned from, shown as "why this route".
    similar: list[dict] = field(default_factory=list)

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
        client_bucket: TokenBucket | None = None,
        daily_per_client_usd: float | None = None,
        searches: DailySpend | None = None,
        last_good: ResponseCache | None = None,
        semantic: SemanticIndex | None = None,
        similar: SimilarQuestions | None = None,
    ):
        self.cfg = cfg
        # "Why this route": the closest practice questions, attached to routed answers.
        self.similar = similar
        # Reworded repeats reuse a cached answer (semantic_cache.py); None: exact repeats only.
        self.semantic = semantic
        # Stale-if-error: the last confident answer per question, served only when every
        # model provider fails, and marked as such.
        self.last_good = last_good or NoCache()
        # Daily spending cap for a public deployment: once today's spend reaches it, only
        # cached answers are served. Concurrent requests can overshoot it by at most one
        # per-request cap each.
        self.daily = daily
        self.daily_max_usd = daily_max_usd
        # Per visitor, on top of the shared limits: one client cannot use them all up.
        self.client_bucket = client_bucket
        self.daily_per_client_usd = daily_per_client_usd
        # Web searches per UTC day (web.daily_search_limit*): counted, not priced, so the
        # dollar caps above count model calls only when this is set.
        self.searches = searches
        web = cfg.routing.web
        self.search_limit = web.daily_search_limit
        self.search_limit_per_client = web.daily_search_limit_per_client
        # Expected cost per route for the policy: the measured model cost plus the search fee.
        specs = cfg.routing.routes
        self.route_costs: dict[str, float] | None = (
            {
                r: (spec.usd or 0.0) + (web.usd_per_search if spec.tool == "web" else 0.0)
                for r, spec in specs.items()
            }
            if all(spec.usd is not None for spec in specs.values())
            else None
        )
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

    @property
    def levels(self) -> dict[str, float]:
        """The accuracy dial: level name -> confidence bar. The default level is tau."""
        rc = self.cfg.routing.router
        return {**rc.levels, rc.default_level: self.tau}

    @property
    def current_tau(self) -> float:
        level = LEVEL.get()
        return self.tau if level is None else self.levels[level]

    async def _check_daily(self, client: str | None = None) -> None:
        if self.daily is None:
            return
        if self.daily_max_usd is not None and await self.daily.spent() >= self.daily_max_usd:
            raise RateLimited(
                f"this demo's daily budget ({_money(self.daily_max_usd)}) is used up; "
                "it resets at 00:00 UTC. Cached answers still work."
            )
        cap = self.daily_per_client_usd
        if client is not None and cap is not None and await self.daily.spent(client) >= cap:
            raise RateLimited(
                f"your daily allowance on this demo ({_money(cap)}) is used up; it resets at "
                "00:00 UTC. Questions asked before still work from the cache."
            )

    async def _spend(self, trace: Trace, client: str | None = None) -> None:
        """Count what a request used against today's limits: dollars, and web searches."""
        usd = trace.model_cost_usd if self.searches is not None else trace.cost_usd
        if self.daily is not None and usd > 0:
            await self.daily.add(usd)
            if client is not None and self.daily_per_client_usd is not None:
                await self.daily.add(usd, client)
        n = sum(int(s.detail.get("searches", 0)) for s in trace.steps if s.kind == "tool")
        if self.searches is not None and n:
            await self.searches.add(n)
            if client is not None and self.search_limit_per_client is not None:
                await self.searches.add(n, client)

    async def _web_allowed(self, client: str | None) -> bool:
        """False once today's search limit (all visitors, or this one) is used up."""
        if self.searches is None:
            return True
        if self.search_limit is not None and await self.searches.spent() >= self.search_limit:
            return False
        cap = self.search_limit_per_client
        return client is None or cap is None or await self.searches.spent(client) < cap

    @property
    def profiles(self) -> list[str]:
        return self.cfg.models.profile_names

    async def answer(
        self,
        query: str | None = None,
        mode: str = "auto",
        audio: bytes | None = None,
        filename: str = "audio.webm",
        image: bytes | None = None,
        image_type: str | None = None,
        client: str | None = None,
        session: str | None = None,
        profile: str = DEFAULT_PROFILE,
        pdf: bytes | None = None,
        accuracy: str | None = None,
    ) -> AnswerResult:
        """Answer one request. `profile` picks the endpoints that serve the tiers ("economy":
        the same models on a cheaper, slower provider); routing and checks are the same.
        `accuracy` picks the router's confidence bar (the accuracy dial; default: tau)."""
        if profile not in self.profiles:
            raise BadRequest(f"profile must be one of {self.profiles}")
        default = self.cfg.routing.router.default_level
        level = accuracy or default
        if level not in self.levels:
            raise BadRequest(f"accuracy must be one of {list(self.levels)}")
        token = PROFILE.set(profile)
        level_token = LEVEL.set(None if level == default else level)
        try:
            res = await self._answer(
                query, mode, audio, filename, image, image_type, client, session, pdf
            )
        finally:
            PROFILE.reset(token)
            LEVEL.reset(level_token)
        res.profile = profile
        res.accuracy = level
        # Flag high-stakes requests in every mode (and from the cache), so the dashboard can
        # say "general information, not professional advice"; auto mode also routes on it.
        if res.risk is None and query and self.cfg.routing.risk.enabled:
            res.risk = detect_risk(res.query or query)
        return res

    async def _answer(
        self,
        query: str | None,
        mode: str,
        audio: bytes | None,
        filename: str,
        image: bytes | None,
        image_type: str | None,
        client: str | None,
        session: str | None,
        pdf: bytes | None = None,
    ) -> AnswerResult:
        if mode not in self.modes:
            raise BadRequest(f"mode must be one of {self.modes}")
        if not query and not audio and not image and not pdf:
            raise BadRequest("send a query, an audio file, an image or a PDF")
        if pdf is not None:
            if audio or image is not None:
                raise BadRequest("send one attachment: a recording, an image or a PDF")
            if mode != "auto":
                raise BadRequest("PDFs are answered from their own text: use auto mode")
            query = query or DEFAULT_PDF_QUESTION
        if image is not None:
            if audio:
                raise BadRequest("send either a recording or an image, not both")
            if mode != "auto":
                raise BadRequest("images are answered by the vision route: use auto mode")
            if not image_type:
                raise BadRequest("unsupported image: send PNG, JPEG, WebP or GIF")
            query = query or DEFAULT_QUESTION
        trace = Trace(query=query or "", mode=mode, session=session)
        transcript = None
        kind = "audio" if audio else "image" if image is not None else "pdf" if pdf else "text"

        if self.bucket is not None and not await self.bucket.acquire():
            raise RateLimited("too many requests; try again shortly")
        if (
            client is not None
            and self.client_bucket is not None
            and not await self.client_bucket.acquire(f"client:{client}")
        ):
            raise RateLimited("you are sending questions too quickly; wait a few seconds")

        if audio:
            if self.audio is None:
                raise BadRequest("audio input is not configured")
            await self._check_daily(client)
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
                await self._spend(trace, client)
                heard = text.strip()[:60]
                raise BadRequest(
                    "No question heard in the recording"
                    + (f' (it sounded like "{heard}")' if heard else "")
                    + ". Try again, a little closer to the microphone."
                )
            query = f"{query}\n{text}".strip() if query else text
            trace.query = query

        # An image request is cached under its question plus the image's content hash, and
        # each serving profile has its own entries (its cost and latency are its own).
        cache_key = query if image is None else f"{query} image {image_digest(image)}"
        if pdf is not None:
            cache_key = f"{query} pdf {image_digest(pdf)}"
        cache_mode = self._cache_mode(mode, PROFILE.get(), LEVEL.get())
        cached = await self.cache.get(cache_key, cache_mode)
        reason = "response cache hit"
        if cached is None and image is None and pdf is None and self.semantic is not None:
            # A reworded repeat of a question answered before (semantic_cache.py).
            near = await asyncio.to_thread(self.semantic.nearest, query, cache_mode)
            if near is not None:
                earlier, sim = near
                cached = await self.cache.get(earlier, cache_mode)
                if cached is None:  # its answer expired: forget the question too
                    self.semantic.remove(earlier, cache_mode)
                else:
                    reason = (
                        f"similar question already answered: “{earlier}” (similarity {sim:.2f})"
                    )
                    trace.add(
                        Step(
                            kind="cache",
                            name="semantic cache hit",
                            detail={"similar_to": earlier, "similarity": round(sim, 3)},
                        )
                    )
        if cached is not None:
            if reason == "response cache hit":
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
                    "reason": reason,
                    "used_large": False,
                    "steps": [s.to_dict() for s in trace.steps],
                }
            )
            await self._save(res, trace, kind)
            await self._spend(trace, client)
            return res

        await self._check_daily(client)
        web_token = WEB_ALLOWED.set(await self._web_allowed(client))
        try:
            if image is not None and image_type is not None:
                res = await self._vision(query, image, image_type, trace)
            elif pdf is not None:
                res = await self._document(query, pdf, trace)
            else:
                res = await self._route_and_answer(query, mode, trace, audio is not None)
                if self.similar is not None and res.router_probs:
                    res.similar = await self._similar(query)
        except AllProvidersFailed as e:
            await self._spend(trace, client)
            log.error("all_providers_failed", trace_id=trace.id, error=str(e))
            stale = await self.last_good.get(cache_key, cache_mode)
            if stale is not None:
                res = self._last_good_result(stale, trace, transcript)
                await self._save(res, trace, kind)
                return res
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
            await self._save(res, trace, kind, status="error")
            raise
        finally:
            WEB_ALLOWED.reset(web_token)
        res.transcript = transcript
        await self._spend(trace, client)
        await self._save(res, trace, kind)
        if not res.low_confidence and res.answer:
            value = {k: v for k, v in res.to_dict().items() if k in CACHED_FIELDS}
            # Built on web search results: about the news, so kept an hour, not a day.
            used_web = any(
                s["name"] == "web_search" and s["detail"].get("results") for s in res.steps
            )
            ttl = self.cfg.routing.cache.web_ttl_s if used_web else None
            await self.cache.set(cache_key, cache_mode, value, ttl_s=ttl)
            await self.last_good.set(cache_key, cache_mode, {**value, "saved_at": time.time()})
            if image is None and pdf is None and self.semantic is not None:
                await asyncio.to_thread(self.semantic.add, query, cache_mode)
        return res

    async def transcribe(
        self, audio: bytes, filename: str = "audio.webm", client: str | None = None
    ) -> str:
        """Speech to text only, for the question box: the asker reads and edits the text, then
        asks. Same rate limits and spending caps as an answer; nothing is routed."""
        if self.audio is None:
            raise BadRequest("audio input is not configured")
        if self.bucket is not None and not await self.bucket.acquire():
            raise RateLimited("too many requests; try again shortly")
        if (
            client is not None
            and self.client_bucket is not None
            and not await self.client_bucket.acquire(f"client:{client}")
        ):
            raise RateLimited("you are sending questions too quickly; wait a few seconds")
        await self._check_daily(client)
        text, cost = await self.audio.transcribe(audio, filename, self.cfg.models.audio)
        if self.daily is not None and cost > 0:
            await self.daily.add(cost)
            if client is not None and self.daily_per_client_usd is not None:
                await self.daily.add(cost, client)
        if heard_nothing(text):
            heard = text.strip()[:60]
            raise BadRequest(
                "No question heard in the recording"
                + (f' (it sounded like "{heard}")' if heard else "")
                + ". Try again, a little closer to the microphone."
            )
        return text.strip()

    async def forget(self, query: str, mode: str, profile: str = DEFAULT_PROFILE) -> bool:
        """Drop a cached answer (and its last-good copy) the asker marked wrong. Image answers
        are cached under the image's content hash, which traces do not keep: not dropped."""
        default = self.cfg.routing.router.default_level
        found = False
        # A wrong answer is dropped at every accuracy level: the asker saw one of them.
        for level in [None, *(lv for lv in self.levels if lv != default)]:
            cache_mode = self._cache_mode(mode, profile, level)
            dropped = await self.cache.delete(query, cache_mode)
            kept = await self.last_good.delete(query, cache_mode)
            if self.semantic is not None:
                self.semantic.remove(query, cache_mode)
            found = found or bool(dropped or kept)
        return found

    async def _similar(self, query: str) -> list[dict]:
        """The closest practice questions; an explanation only, so a failure costs nothing."""
        try:
            return await asyncio.to_thread(self.similar.nearest, query)  # type: ignore[union-attr]
        except Exception as e:
            log.warning("similar_questions_failed", error=str(e))
            return []

    @staticmethod
    def _cache_mode(mode: str, profile: str, level: str | None) -> str:
        """The cache's mode key: each serving profile and, in auto mode, each accuracy level
        has its own entries (their routes, costs and latencies are their own)."""
        key = mode if profile == DEFAULT_PROFILE else f"{mode}@{profile}"
        return f"{key}~{level}" if level and mode == "auto" else key

    def _last_good_result(
        self, stale: dict[str, Any], trace: Trace, transcript: str | None
    ) -> AnswerResult:
        """Every provider failed: the last confident answer to this question, flagged low
        confidence with its age, rather than an error."""
        saved_at = stale.pop("saved_at", None)
        age = _age(time.time() - saved_at) if saved_at else "earlier"
        why = f"every model provider failed; this is the last good answer, saved {age}"
        trace.add(Step(kind="cache", name="last good answer", detail={"reason": why}))
        return AnswerResult(
            **{
                **{k: v for k, v in stale.items() if k in CACHED_FIELDS},
                "trace_id": trace.id,
                "cached": True,
                "fallback": True,
                "low_confidence": True,
                "cost_usd": trace.cost_usd,
                "latency_ms": trace.elapsed_ms,
                "escalations": 0,
                "transcript": transcript,
                "reason": why,
                "used_large": False,
                "steps": [s.to_dict() for s in trace.steps],
            }
        )

    async def _document(self, query: str, pdf: bytes, trace: Trace) -> AnswerResult:
        """A PDF is attached: answer from its passages that bear on the question, on the small
        model first, then up the ladder (large, then the top model) with the same checks as
        any route. Passages are picked locally (tools/pdf.py), so reading costs nothing."""
        t0 = time.perf_counter()
        try:
            pages = await extract_pages(pdf)
        except PdfError as e:
            raise BadRequest(str(e)) from e
        retriever = self.executor.retriever
        embed = getattr(getattr(retriever, "embedder", None), "embed", None)
        passages = await asyncio.to_thread(select_passages, query, pages, embed)
        trace.memo["pdf_passages"] = passages
        trace.add(
            Step(
                kind="tool",
                name="pdf",
                latency_ms=(time.perf_counter() - t0) * 1000,
                detail={
                    "pages": len(pages),
                    "chars": sum(len(p) for p in pages),
                    "passages_used": len(passages),
                    "pages_used": sorted({no for no, _ in passages}),
                },
            )
        )
        esc = self.cfg.routing.escalation
        rungs = [
            Plan("small_pdf", "small", ("pdf",)),
            Plan("large_pdf", esc.rung1_tier, ("pdf",)),
            Plan("top_pdf", esc.rung2_tier, ("pdf",)),
        ][: esc.max_rungs + 1]
        why = "a PDF is attached: answered from its passages that bear on the question"
        extra: dict[str, Any] = {"complexity": "moderate", "plan": [r.name for r in rungs]}
        trace.add(
            Step(
                kind="route",
                name="decision",
                detail={"route": "small_pdf", "reason": why, **extra, **_profile_detail()},
            )
        )
        budget = RequestBudget(
            self.cfg.budgets.per_request.max_usd, self.cfg.budgets.per_request.max_ms
        )
        return await self._climb(query, "small_pdf", rungs, {}, trace, why, budget, extra)

    async def _vision(
        self, query: str, image: bytes, image_type: str, trace: Trace
    ) -> AnswerResult:
        """Vision route. The router scores text only, so the input decides: an image is read by
        the vision model in one call, then gets the free answer check. There is no stronger
        vision model to escalate to, so a failed check is returned flagged low confidence."""
        extra: dict[str, Any] = {"complexity": "vision", "plan": ["vision"]}
        trace.add(
            Step(
                kind="route",
                name="decision",
                detail={
                    "route": "vision",
                    "reason": "an image is attached, so vision processing is required",
                    **extra,
                },
            )
        )
        c = await self.executor.gw.complete(
            "vision",
            [vision_message(query, image, image_type)],
            system=SYSTEM_VISION,
            trace=trace,
            kind="route",
            name="vision",
        )
        answer = parse_answer(c.text)
        problem = answer_problem(query, answer)
        trace.add(Step(kind="confidence", name="vision", detail={"answer_check": problem or "ok"}))
        attempt = Attempt(
            plan=Plan("vision", "vision"), rung=0, answer=answer, samples=[answer], agreement=None
        )
        reason = "image attached: read by the vision model; answer check " + (
            "passed" if problem is None else f"failed ({problem})"
        )
        return self._result(
            trace,
            query,
            "auto",
            "vision",
            "vision",
            None,
            attempt,
            0,
            reason,
            low=problem is not None,
            **extra,
        )

    async def _small_talk(self, query: str, trace: Trace) -> AnswerResult:
        """A greeting or thanks is not a question: the cheapest model answers it once, with no
        tools, checks or escalation (it used to reach the web route and escalate twice)."""
        route = self.cfg.route_names[0]
        why = "not a question (greeting or thanks): smallest model, no tools or checks"
        extra: dict[str, Any] = {"complexity": "easy", "plan": [route]}
        trace.add(
            Step(kind="route", name="decision", detail={"route": route, "reason": why, **extra})
        )
        attempt = await self.executor.run(plan_for_route(self.cfg, route), query, trace)
        return self._result(trace, query, "auto", route, route, None, attempt, 0, why, **extra)

    def _complexity(self, route: str, p: float) -> str:
        if p < self.current_tau:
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
                    detail={"route": route, "reason": why, "plan": [route], **_profile_detail()},
                )
            )
            attempt = await self.executor.run(plan, query, trace, rung=0, samples=1)
            return self._result(
                trace, query, mode, route, route, None, attempt, 0, why, plan=[route]
            )

        if is_small_talk(query):
            return await self._small_talk(query, trace)
        # Complexity estimator: the router predicts each route's chance of success.
        probs = await self.router.predict(query, is_audio)
        routes = self.cfg.routing.routes
        # Today's search limit used up: with a free fallback (Wikipedia) the web route still
        # works at no fee; without one it is not chosen and the top rung drops web search.
        web_ok = WEB_ALLOWED.get() or bool(getattr(self.executor.web, "free_fallback", False))
        no_web = () if web_ok else tuple(r for r, s in routes.items() if s.tool == "web")
        # A request for personal medical, legal, financial or security advice (risk.py): the
        # large model from the start, the full check every time, and a higher bar.
        rc = self.cfg.routing.risk
        risk = detect_risk(query) if rc.enabled else None
        no_small = tuple(r for r, s in routes.items() if s.tier == "small") if risk else ()
        route, why = choose_route(
            probs,
            self.cfg.route_names,
            self.current_tau,
            costs=self.route_costs,
            tie=self.cfg.routing.router.tie,
            blocked=no_web + no_small,
        )
        if no_web:
            why = f"{why}; web search paused (today's search limit is used up)"
        elif not WEB_ALLOWED.get():
            why = f"{why}; today's search limit is used up, so web search uses Wikipedia (free)"
        if risk:
            why = (
                f"{why}; high-stakes request ({risk.replace('_', '-')}): the large model, "
                f"full checks and a confidence bar of {rc.accept:.2f}"
            )
        p = probs.get(route, 0.0)
        # Model/tool graph: the chosen route, then the rungs it escalates to if unsure.
        rungs = (
            ladder(self.cfg, route, web_allowed=web_ok)
            if self.escalate
            else [plan_for_route(self.cfg, route)]
        )
        extra: dict[str, Any] = {
            "complexity": "high-risk" if risk else self._complexity(route, p),
            "plan": [r.name for r in rungs],
            "risk": risk,
        }
        trace.add(
            Step(
                kind="route",
                name="decision",
                detail={
                    "route": route,
                    "reason": why,
                    "probs": probs,
                    "tau": self.current_tau,
                    **extra,
                    **_profile_detail(),
                },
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
        # Never below the request's own bar: on "careful", a route that missed the bar must get
        # the full check, not the shortcut meant for confident routes.
        skip_bar = (
            None if conf_cfg.skip_above is None else max(conf_cfg.skip_above, self.current_tau)
        )
        if skip_bar is not None and p >= skip_bar and not risk:
            attempt = await self.executor.run(rungs[0], query, trace, rung=0, samples=1)
            problem = attempt.tool_problem or answer_problem(query, attempt.answer)
            trace.add(
                Step(
                    kind="confidence",
                    name=route,
                    detail={
                        "skipped": True,
                        "router_p": round(p, 3),
                        "skip_above": skip_bar,
                        "answer_check": problem or "ok",
                    },
                )
            )
            skipped = f"checks skipped (router p {p:.2f} ≥ {skip_bar:.2f})"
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
        return await self._climb(
            query,
            route,
            rungs,
            probs,
            trace,
            why,
            budget,
            extra,
            accept=rc.accept if risk else None,
        )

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
        accept: float | None = None,
    ) -> AnswerResult:
        """Confidence check and escalation: answer, score, and climb the ladder until an
        answer reaches `accept`, the budget runs out, or the ladder ends. The per-request cost
        cap counts model calls only; tool fees are tracked in the trace but do not block an
        escalation. Escalations (rungs above 0) are cut off at the latency cap."""
        conf_cfg = self.cfg.routing.confidence
        bar = conf_cfg.accept if accept is None else accept  # higher for high-stakes requests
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
                    "accept": bar,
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
                        **({"tool_problem": attempt.tool_problem} if attempt.tool_problem else {}),
                    },
                )
            )
            # An answer given without the context its tool should have found is never
            # accepted outright, and loses to any answer that had its context.
            has_context = attempt.tool_problem is None
            if best is None or (has_context, conf.calibrated) > (
                best[0].tool_problem is None,
                best[1].calibrated,
            ):
                best = (attempt, conf)
            if has_context and conf.calibrated >= bar:
                stop_reason = (
                    why if rung == 0 else (f"{why}; accepted at rung {rung} ({plan.name})")
                )
                break
        else:
            stop_reason = f"{why}; ladder exhausted below accept={bar}"

        if best is None:
            raise AllProvidersFailed("no rung produced an answer")
        attempt, conf = best
        low = conf.calibrated < bar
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
        risk: str | None = None,
    ) -> AnswerResult:
        if attempt is not None and attempt.tool_problem:
            # Say so, and keep the answer out of the cache (only confident answers go there).
            low = True
            reason = f"{reason}; {attempt.tool_problem}, so this answer had no such context"
        steps = [s.to_dict() for s in trace.steps]
        used_large = any(
            s["kind"] in ("route", "sample")
            and s["detail"].get("tier") in ("large", "top", "vision")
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
            risk=risk,
        )

    def baseline_cost(self, profile: str | None = None) -> float:
        """What the fixed pipeline costs per question (models.yaml estimate), under `profile`
        (default: the request being answered)."""
        est = self.cfg.budgets.fixed_pipeline_estimate
        tier = self.cfg.routing.routes[self.cfg.routing.fixed_route].tier
        tier = self.cfg.models.profiles.get(profile or PROFILE.get(), {}).get(tier, tier)
        return self.cfg.models.models[tier].cost(est.tokens_in, est.tokens_out)

    def baselines(self) -> dict[str, float]:
        return {p: self.baseline_cost(p) for p in self.profiles}

    async def _save(
        self, res: AnswerResult, trace: Trace, input_kind: str, status: str = "ok"
    ) -> None:
        res.latency_ms = trace.elapsed_ms
        res.steps = [s.to_dict() for s in trace.steps]
        row = TraceRow(
            id=res.trace_id,
            query=res.query or "",
            input_kind=input_kind,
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
            session_id=trace.session,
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
