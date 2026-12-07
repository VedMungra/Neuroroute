"""Routes are plans: a model tier plus the tools that feed it. The executor runs a plan,
taking one or more samples, and returns an Attempt."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import date

import httpx

from neuroroute.answers import majority, parse_answer
from neuroroute.config import AppConfig
from neuroroute.providers.gateway import Gateway
from neuroroute.router.features import is_time_sensitive
from neuroroute.tools.calculator import CalcError, evaluate, extract_expression, format_number
from neuroroute.tools.retrieval import Retriever
from neuroroute.tools.web import WebSearch
from neuroroute.trace import Step, Trace

SYSTEM = (
    "You answer questions precisely. Reason briefly, then end with one line in the form "
    "'Answer: <short answer>'. The short answer is a few words or a number, no explanation."
)
SYSTEM_CONTEXT = (
    SYSTEM + " Use the context when it is relevant. If it does not contain the answer, answer "
    "from your own knowledge."
)
# Web context carries the date: without it the model takes "most recent" to mean the latest
# event it knows from training, even when the sources describe a newer one.
SYSTEM_WEB = (
    SYSTEM_CONTEXT + " Today's date is {today}. For questions about the latest or most recent "
    "event, trust the newest dated source over older ones and over your own knowledge."
)
# No mention of a "calculator": gpt-oss took that as an invitation to call a tool, and Groq
# rejects tool calls when none are offered (29 failed small_math cells in the first oracle run).
# The expression is still evaluated by our own calculator (tools/calculator.py).
SYSTEM_MATH = (
    "You solve arithmetic word problems. Reply in plain text only: do not call any tools or "
    "functions. Write ONE arithmetic expression that computes the final answer, using only "
    "numbers, + - * / // % ** and parentheses, between <expr> and </expr>; it will be evaluated "
    "for you. Then end with 'Answer: <number>'."
)


@dataclass(frozen=True)
class Plan:
    name: str
    tier: str
    tools: tuple[str, ...] = ()

    @property
    def uses_large_model(self) -> bool:
        return self.tier in ("large", "top")


@dataclass
class Attempt:
    plan: Plan
    rung: int
    answer: str
    samples: list[str]
    agreement: float | None  # None when only one sample was taken
    sources: list[dict] = field(default_factory=list)
    cost_usd: float = 0.0
    error: str | None = None
    # A tool the plan needs failed or found nothing ("web search failed: ..."), so the answer
    # came without that context. The engine treats it like a failed answer check.
    tool_problem: str | None = None


# False while a request may not search: today's search limit is used up (engine.py sets it).
WEB_ALLOWED: ContextVar[bool] = ContextVar("neuroroute_web_allowed", default=True)
WEB_PAUSED = "web search paused: today's search limit is used up"


def trim_words(text: str, limit: int | None) -> str:
    """At most `limit` characters, cut at a word boundary."""
    if limit is None or len(text) <= limit:
        return text
    return text[:limit].rsplit(" ", 1)[0].rstrip(",;:") + " …"


def _refused_search(trace: Trace) -> int | None:
    """The HTTP status of a web search refused earlier in this request (a client error), if any."""
    for s in trace.steps:
        if s.name == "web_search" and s.detail.get("refused"):
            return int(s.detail["refused"])
    return None


def plan_for_route(cfg: AppConfig, route: str) -> Plan:
    spec = cfg.routing.routes[route]
    return Plan(route, spec.tier, () if spec.tool == "none" else (spec.tool,))


class Executor:
    def __init__(
        self,
        cfg: AppConfig,
        gateway: Gateway,
        retriever: Retriever | None,
        web: WebSearch | None,
        today: Callable[[], date] = date.today,
        search_fee_usd: float | None = None,
    ):
        self.cfg = cfg
        self.gw = gateway
        self.retriever = retriever
        self.web = web
        self.today = today  # eval pins this so replayed prompts stay identical
        self.search_fee_usd = (
            cfg.routing.web.usd_per_search if search_fee_usd is None else search_fee_usd
        )

    # -- context -----------------------------------------------------------------------
    async def _context(self, plan: Plan, query: str, trace: Trace, rung: int):
        """(context text, sources, problem). problem names a tool that failed or found
        nothing, so the caller knows the answer came without it."""
        blocks: list[str] = []
        sources: list[dict] = []
        problems: list[str] = []
        if "rag" in plan.tools and self.retriever is not None:
            t0 = time.perf_counter()
            try:
                hits = await self.retriever.search(query, self.cfg.routing.retrieval.top_k)
                for h in hits:
                    blocks.append(f"[doc {h.id}] {h.title}\n{h.text}")
                    sources.append(
                        {
                            "type": "doc",
                            "id": h.id,
                            "title": h.title,
                            "score": round(h.score, 3),
                            "text": h.text[:400],
                        }
                    )
                detail = {"hits": len(hits)}
                if not hits:
                    problems.append("document search found nothing")
            except Exception as e:  # retrieval down: answer without it, and say so
                detail = {"error": str(e)[:200]}
                problems.append("document search failed")
            trace.add(
                Step(
                    kind="tool",
                    name="retrieval",
                    rung=rung,
                    latency_ms=(time.perf_counter() - t0) * 1000,
                    detail=detail,
                )
            )
        if "pdf" in plan.tools:
            # Passages of the attached PDF, picked once for the request (engine._document).
            passages = trace.memo.get("pdf_passages", [])
            for no, text in passages:
                blocks.append(f"[page {no}]\n{text}")
                sources.append(
                    {"type": "pdf", "title": f"Page {no} of your PDF", "text": text[:400]}
                )
            if not passages:
                problems.append("no text found in the PDF")
        refused = _refused_search(trace) if "web" in plan.tools else None
        recent = is_time_sensitive(query) and self.cfg.routing.web.recent_window
        memo_key = f"web|{recent or ''}|{query}"
        # Today's search limit used up: a free fallback (Wikipedia) still searches; without
        # one, the web step is skipped.
        paid = WEB_ALLOWED.get()
        free = bool(getattr(self.web, "free_fallback", False))
        if "web" in plan.tools and self.web is not None and not paid and not free:
            problems.append(WEB_PAUSED)
            trace.add(
                Step(
                    kind="tool",
                    name="web_search",
                    rung=rung,
                    detail={"skipped": True, "error": WEB_PAUSED, "searches": 0},
                )
            )
        elif "web" in plan.tools and self.web is not None and memo_key in trace.memo:
            # Found at an earlier rung of this request: reuse it rather than pay again.
            res = trace.memo[memo_key]
            self._web_blocks(res, blocks, sources)
            if not res:
                problems.append("web search found nothing")
            trace.add(
                Step(
                    kind="tool",
                    name="web_search",
                    rung=rung,
                    detail={"reused": True, "results": len(res), "searches": 0},
                )
            )
        elif "web" in plan.tools and self.web is not None and refused is not None:
            # A client error (such as 432, the plan's usage limit) will not clear up within one
            # request: later rungs skip the search instead of retrying it.
            problems.append("web search failed")
            trace.add(
                Step(
                    kind="tool",
                    name="web_search",
                    rung=rung,
                    detail={
                        "skipped": True,
                        "error": f"not retried: refused earlier in this request (HTTP {refused})",
                        "searches": 0,
                    },
                )
            )
        elif "web" in plan.tools and self.web is not None:
            t0 = time.perf_counter()
            searches = 0

            def count_search() -> None:
                nonlocal searches
                searches += 1

            try:
                res = await self.web.search(
                    query,
                    self.cfg.routing.web.max_results,
                    recent_window=recent or None,
                    on_call=count_search,
                    **({} if paid else {"paid": False}),
                )
                trace.memo[memo_key] = res
                self._web_blocks(res, blocks, sources)
                detail = {"results": len(res), "recent_window": recent or None}
                if res:
                    detail["provider"] = getattr(res[0], "source", "tavily")
                if not res:
                    problems.append("web search found nothing")
            except Exception as e:  # e.g. the search quota is used up
                detail = {"error": str(e)[:200]}
                if isinstance(e, httpx.HTTPStatusError) and 400 <= e.response.status_code < 500:
                    detail["refused"] = e.response.status_code
                problems.append("web search failed")
            detail["searches"] = searches  # each one is billed, even if a later one failed
            trace.add(
                Step(
                    kind="tool",
                    name="web_search",
                    rung=rung,
                    cost_usd=searches * self.search_fee_usd,
                    latency_ms=(time.perf_counter() - t0) * 1000,
                    detail=detail,
                )
            )
        return "\n\n".join(blocks), sources, "; ".join(problems) or None

    def _web_blocks(self, res: list, blocks: list[str], sources: list[dict]) -> None:
        keep = self.cfg.routing.web.max_chars_per_result
        for r in res:
            date = f" ({r.published})" if r.published else ""
            blocks.append(f"[web] {r.title}{date} {r.url}\n{trim_words(r.content, keep)}")
            sources.append(
                {
                    "type": "web",
                    "title": r.title,
                    "url": r.url,
                    "published": r.published,
                    "text": r.content[:400],
                    "provider": getattr(r, "source", "tavily"),
                }
            )

    # -- one sample --------------------------------------------------------------------
    async def _sample(
        self, plan: Plan, query: str, context: str, trace: Trace, rung: int, idx: int
    ) -> str:
        temperature = 0.0 if idx == 0 else self.cfg.routing.confidence.sample_temperature
        kind = "route" if idx == 0 else "sample"
        if "math" in plan.tools:
            c = await self.gw.complete(
                plan.tier,
                [{"role": "user", "content": query}],
                system=SYSTEM_MATH,
                temperature=temperature,
                sample_idx=idx,
                trace=trace,
                kind=kind,
                name=plan.name,
                rung=rung,
            )
            expr = extract_expression(c.text)
            if expr:
                t0 = time.perf_counter()
                try:
                    value = format_number(evaluate(expr))
                    trace.add(
                        Step(
                            kind="tool",
                            name="calculator",
                            rung=rung,
                            latency_ms=(time.perf_counter() - t0) * 1000,
                            detail={"expr": expr, "value": value},
                        )
                    )
                    return value
                except CalcError as e:
                    trace.add(
                        Step(
                            kind="tool",
                            name="calculator",
                            rung=rung,
                            detail={"expr": expr, "error": str(e)},
                        )
                    )
            return parse_answer(c.text)

        if context:
            content = f"Context:\n{context}\n\nQuestion: {query}"
            if "web" in plan.tools:
                system = SYSTEM_WEB.format(today=self.today().isoformat())
            else:
                system = SYSTEM_CONTEXT
        else:
            content, system = query, SYSTEM
        c = await self.gw.complete(
            plan.tier,
            [{"role": "user", "content": content}],
            system=system,
            temperature=temperature,
            sample_idx=idx,
            trace=trace,
            kind=kind,
            name=plan.name,
            rung=rung,
        )
        return parse_answer(c.text)

    # -- run a plan --------------------------------------------------------------------
    async def run(
        self, plan: Plan, query: str, trace: Trace, rung: int = 0, samples: int = 1
    ) -> Attempt:
        cost_before = trace.cost_usd
        context, sources, tool_problem = await self._context(plan, query, trace, rung)
        results = await asyncio.gather(
            *[self._sample(plan, query, context, trace, rung, i) for i in range(samples)],
            return_exceptions=True,
        )
        answers = [r for r in results if isinstance(r, str)]
        errors = [r for r in results if isinstance(r, BaseException)]
        if not answers:
            raise errors[0]
        answer, agree = majority(answers)
        return Attempt(
            plan=plan,
            rung=rung,
            answer=answer,
            samples=answers,
            agreement=agree if len(answers) > 1 else None,
            sources=sources,
            cost_usd=trace.cost_usd - cost_before,
            error=str(errors[0])[:200] if errors else None,
            tool_problem=tool_problem,
        )

    def estimate_cost(self, plan: Plan, samples: int = 1) -> float:
        """Rough pre-call estimate, used to decide whether a rung fits the budget."""
        m = self.gw.model_for(plan.tier)
        tokens_in = 300 + (900 if {"rag", "web"} & set(plan.tools) else 0)
        tokens_out = int(m.max_tokens * 0.35)
        return m.cost(tokens_in, tokens_out) * samples
