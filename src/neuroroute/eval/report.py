"""docs/results.json (served at /v1/benchmark), docs/results.md and the README figures."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

DOCS = Path("docs")
FIG = DOCS / "figures"
INR_PER_USD = 95
# Tavily pay-as-you-go price for one basic search (1 credit), checked December 2026. The free
# plan includes 1,000 searches a month. Measured costs count model tokens only.
TAVILY_USD_PER_SEARCH = 0.008
TAVILY_FREE_SEARCHES_PER_MONTH = 1000

LABELS = {
    "always_small": "Always small (gpt-oss-20b)",
    "fixed": "Always large + RAG (fixed pipeline)",
    "knn": "kNN router",
    "neuroroute_no_escalation": "NeuroRoute, router only (ablation)",
    "neuroroute": "NeuroRoute",
    "oracle": "Oracle (upper bound)",
}


def plot_cost_accuracy(
    sweep: list[dict], points: dict[str, dict], path: Path, label: str = "test split"
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=150)
    xs = [s["avg_cost_usd"] * 1000 for s in sweep]
    ys = [100 * s["accuracy"] for s in sweep]
    ax.plot(xs, ys, "-o", color="#2563eb", ms=4, lw=1.8, label="NeuroRoute, τ sweep")
    last = None
    for s, x, y in zip(sweep, xs, ys, strict=True):
        # label every 0.1 of τ, skipping points that sit on the previous label
        if round(s["tau"] * 100) % 10 == 0 and (x, y) != last:
            ax.annotate(
                f"τ={s['tau']:.1f}",
                (x, y),
                textcoords="offset points",
                xytext=(4, -10),
                fontsize=7,
                color="#475569",
            )
            last = (x, y)
    marks = {
        "always_small": ("s", "#64748b"),
        "fixed": ("D", "#dc2626"),
        "knn": ("^", "#d97706"),
        "oracle": ("*", "#16a34a"),
        "neuroroute": ("o", "#1d4ed8"),
    }
    for k, (m, col) in marks.items():
        if k in points:
            p = points[k]
            ax.scatter(
                p["avg_cost_usd"] * 1000,
                100 * p["accuracy"],
                marker=m,
                s=70,
                color=col,
                zorder=5,
                label=LABELS[k],
            )
    ax.set_xlabel("Average cost per query (USD × 10⁻³)")
    ax.set_ylabel(f"Accuracy on {label} (%)")
    ax.set_title(f"Cost vs accuracy, held-out {label}")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7, loc="lower right", frameon=False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def plot_reliability(bins: list[dict], ece: float, path: Path, label: str = "test split") -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(4.5, 4.5), dpi=150)
    ax.plot([0, 1], [0, 1], "--", color="#94a3b8", lw=1, label="perfect calibration")
    ax.plot(
        [b["confidence"] for b in bins],
        [b["accuracy"] for b in bins],
        "-o",
        color="#2563eb",
        label=f"NeuroRoute (ECE {ece:.3f})",
    )
    for b in bins:
        ax.annotate(
            str(b["n"]),
            (b["confidence"], b["accuracy"]),
            textcoords="offset points",
            xytext=(4, 4),
            fontsize=7,
            color="#475569",
        )
    ax.set_xlabel("Calibrated confidence")
    ax.set_ylabel("Observed accuracy")
    ax.set_title(f"Reliability diagram, {label}")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7, loc="upper left", frameon=False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def headline(results: dict) -> str:
    """One sentence that claims only what the tests support: an accuracy difference only when
    McNemar p < 0.05, a cost or latency change only when its 95% interval excludes zero."""
    s, sig = results["strategies"], results["significance"]
    d = 100 * (s["neuroroute"]["accuracy"] - s["fixed"]["accuracy"])
    p = sig["mcnemar"]["p_value"]
    if p < 0.05:
        acc = f"{abs(d):.1f} points {'more' if d > 0 else 'less'} accurate (McNemar p = {p:.3f})"
    else:
        acc = f"as accurate within noise ({d:+.1f} points, McNemar p = {p:.2f})"
    save, (lo, hi) = sig["cost_saving"]["saving_pct"], sig["cost_saving"]["ci95"]
    ci = f"95% CI {lo:.0f}% to {hi:.0f}%"
    if lo > 0:
        cost = f"{save:.0f}% cheaper ({ci})"
    elif hi < 0:
        cost = f"{-save:.0f}% more expensive ({ci} saving)"
    else:
        cost = f"not clearly cheaper ({save:.0f}% saving, {ci})"
    red, (lo, hi) = sig["p95_latency"]["reduction_pct"], sig["p95_latency"]["ci95"]
    ci = f"95% CI {lo:.0f}% to {hi:.0f}% reduction"
    if lo > 0:
        lat = f"p95 latency fell by {red:.0f}% ({ci})"
    elif hi < 0:
        lat = f"p95 latency rose by {-red:.0f}% ({ci})"
    else:
        lat = f"p95 latency showed no clear change ({ci})"
    return f"Against the fixed pipeline, NeuroRoute was {acc} and {cost}; {lat}."


def breakdown(rows: list[dict]) -> dict:
    """Two more readings of the per-question benchmark rows. The fixed pipeline has no web
    search, so current events alone move the headline; the first reading leaves them out.
    The second compares full NeuroRoute with the router-only ablation: what did the
    confidence checks and escalation change?"""
    from neuroroute.eval import stats

    by: dict[str, dict[str, dict]] = {}
    for r in rows:
        by.setdefault(r["strategy"], {})[r["id"]] = r
    nr, fx = by["neuroroute"], by["fixed"]
    sel = [i for i in fx if fx[i]["category"] != "current" and i in nr]

    def summ(name: str) -> dict:
        rs = [by[name][i] for i in sel if i in by[name]]
        return {
            "accuracy": float(np.mean([r["correct"] for r in rs])),
            "avg_cost_usd": float(np.mean([r["cost_usd"] for r in rs])),
        }

    out: dict = {
        "without_current": {
            "n": len(sel),
            "strategies": {k: summ(k) for k in LABELS if k in by},
            "mcnemar": stats.mcnemar_test(
                [nr[i]["correct"] for i in sel], [fx[i]["correct"] for i in sel]
            ),
            "cost_saving": stats.bootstrap_saving(
                [nr[i]["cost_usd"] for i in sel], [fx[i]["cost_usd"] for i in sel]
            ),
        }
    }
    ro = by.get("neuroroute_no_escalation")
    if ro:
        ids = [i for i in nr if i in ro]
        cost_nr = sum(nr[i]["cost_usd"] for i in ids)
        cost_ro = sum(ro[i]["cost_usd"] for i in ids)
        out["checks"] = {
            "n": len(ids),
            "fixed_by_checks": sum(nr[i]["correct"] and not ro[i]["correct"] for i in ids),
            "broken_by_checks": sum(ro[i]["correct"] and not nr[i]["correct"] for i in ids),
            "escalated": sum((nr[i].get("escalations") or 0) > 0 for i in ids),
            "extra_cost_pct": 100 * (cost_nr / cost_ro - 1) if cost_ro else 0.0,
        }
    out["web_search"] = {
        "usd_per_search": TAVILY_USD_PER_SEARCH,
        "free_per_month": TAVILY_FREE_SEARCHES_PER_MONTH,
        "strategies": {
            k: {
                "n": len(by[k]),
                "questions": sum(_used_web(r) for r in by[k].values()),
                "avg_cost_usd": float(np.mean([r["cost_usd"] for r in by[k].values()])),
            }
            for k in ("neuroroute", "neuroroute_no_escalation", "fixed")
            if k in by
        },
    }
    return out


def _used_web(row: dict) -> bool:
    """The question was routed to, or answered by, a route with web search. A lower bound on
    searches: an escalation that searched but whose answer was not kept does not show here."""
    return any("web" in (row.get(k) or "") for k in ("route", "final_route"))


def _breakdown_lines(b: dict) -> list[str]:
    w = b["without_current"]
    lines = [
        "",
        "## Without current events",
        "",
        "The fixed pipeline has no web search, so it cannot answer current-events questions. "
        f"Leaving those out ({w['n']} questions):",
        "",
        "| Strategy | Accuracy | Avg cost per query |",
        "| --- | --- | --- |",
        *[
            f"| {LABELS[k]} | {100 * s['accuracy']:.1f}% | ${s['avg_cost_usd']:.6f} |"
            for k, s in w["strategies"].items()
        ],
        "",
        f"- McNemar exact test, NeuroRoute vs fixed pipeline: p = {w['mcnemar']['p_value']:.3f} "
        f"(NeuroRoute only right: {w['mcnemar']['a_only_correct']}, fixed only right: "
        f"{w['mcnemar']['b_only_correct']}).",
        f"- Cost saving vs fixed pipeline: {w['cost_saving']['saving_pct']:.1f}% (bootstrap 95% CI "
        f"{w['cost_saving']['ci95'][0]:.1f}% to {w['cost_saving']['ci95'][1]:.1f}%).",
    ]
    c = b.get("checks")
    if c:
        lines += [
            "",
            "## What the confidence checks added",
            "",
            f"Full NeuroRoute against the router-only ablation on the same {c['n']} questions: "
            f"the checks turned {c['fixed_by_checks']} wrong answers right and "
            f"{c['broken_by_checks']} right answers wrong, {c['escalated']} questions escalated, "
            f"and the cost rose by {c['extra_cost_pct']:.0f}%.",
        ]
    ws = b.get("web_search")
    if ws:
        lines += _web_search_lines(ws)
    return lines


def _web_search_lines(ws: dict) -> list[str]:
    price, st = ws["usd_per_search"], ws["strategies"]

    def with_fees(s: dict) -> float:
        return s["avg_cost_usd"] + price * s["questions"] / s["n"]

    lines = [
        "",
        "## Web search fees",
        "",
        "The costs above count model tokens only. Retrieval searches our own Qdrant index and "
        "costs nothing per question; web search calls Tavily, which charges per search. "
        f"Tavily's free plan includes {ws['free_per_month']:,} searches a month; above that, "
        f"pay-as-you-go is ${price:.3f} per basic search (Tavily pricing, December 2026). "
        "At that rate:",
        "",
        "| Strategy | Questions with a web search | Model cost per query | With search fees |",
        "| --- | --- | --- | --- |",
        *[
            f"| {LABELS[k]} | {s['questions']} of {s['n']} | ${s['avg_cost_usd']:.6f} | "
            f"${with_fees(s):.6f} |"
            for k, s in st.items()
        ],
        "",
        "The counts are lower bounds: a recent-news search that finds nothing is followed by an "
        "open-web search, and an escalation to the top rung searches again.",
    ]
    nr, fx = st.get("neuroroute"), st.get("fixed")
    if nr and fx:
        lines[-1] += (
            " Within the free plan, NeuroRoute is cheaper than the fixed pipeline; above it, "
            "NeuroRoute costs more per question, because the fixed pipeline never searches the "
            "web."
            if with_fees(nr) > with_fees(fx)
            else " NeuroRoute stays cheaper than the fixed pipeline even at the paid rate."
        )
    return lines


def _fmt_row(name: str, s: dict) -> str:
    return (
        f"| {name} | {100 * s['accuracy']:.1f}% | ${s['avg_cost_usd']:.6f} "
        f"(₹{s['avg_cost_usd'] * INR_PER_USD:.4f}) | {s['p50_ms']:.0f} ms | "
        f"{s['p95_ms']:.0f} ms | {100 * s['large_calls_rate']:.0f}% |"
    )


def write(results: dict) -> None:
    DOCS.mkdir(exist_ok=True)
    (DOCS / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    s = results["strategies"]
    split = "fresh test" if results.get("split") == "fresh" else "test"
    lines = [
        "# Results",
        "",
        f"Held-out {split} split, {results['n_test']} queries, run on {results['date']}. "
        f"τ = {results['tau']:.2f}, accept = {results['accept']:.2f}. "
        "Latency is end-to-end, rebuilt from the recorded latency of each call. Costs are "
        "model tokens only; web search fees are covered under *Web search fees*.",
        "",
        f"**{results['headline']}**",
        "",
        *[line for n in results.get("notes", []) for line in (f"> {n}", "")],
        "| Strategy | Accuracy | Avg cost per query | p50 latency | p95 latency | "
        "Large-model calls |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for k in LABELS:
        if k in s:
            lines.append(_fmt_row(LABELS[k], s[k]))
    sig = results["significance"]
    lines += [
        "",
        "## Significance",
        "",
        f"- McNemar exact test, NeuroRoute vs fixed pipeline: p = {sig['mcnemar']['p_value']:.3f} "
        f"(NeuroRoute only right: {sig['mcnemar']['a_only_correct']}, fixed only right: "
        f"{sig['mcnemar']['b_only_correct']}).",
        f"- Cost saving vs fixed pipeline: {sig['cost_saving']['saving_pct']:.1f}% "
        f"(bootstrap 95% CI {sig['cost_saving']['ci95'][0]:.1f}% to "
        f"{sig['cost_saving']['ci95'][1]:.1f}%).",
        f"- p95 latency reduction: {sig['p95_latency']['reduction_pct']:.1f}% "
        f"(95% CI {sig['p95_latency']['ci95'][0]:.1f}% to {sig['p95_latency']['ci95'][1]:.1f}%).",
        f"- Expected calibration error: {results['calibration']['ece']:.3f}.",
        *(_breakdown_lines(results["breakdown"]) if results.get("breakdown") else []),
        "",
        "## Per category accuracy",
        "",
        "| Strategy | " + " | ".join(sorted(s["fixed"]["per_category"])) + " |",
        "| --- |" + " --- |" * len(s["fixed"]["per_category"]),
    ]
    for k in LABELS:
        if k in s:
            cats = s[k]["per_category"]
            lines.append(
                f"| {LABELS[k]} | "
                + " | ".join(
                    f"{100 * cats.get(c, 0):.0f}%" for c in sorted(s["fixed"]["per_category"])
                )
                + " |"
            )
    lines += [
        "",
        "## Route mix (NeuroRoute, final route)",
        "",
        "| Route | Share |",
        "| --- | --- |",
        *[f"| {r} | {100 * v:.0f}% |" for r, v in results["route_mix"].items()],
        "",
        "## Figures",
        "",
        "![Cost vs accuracy](figures/cost_accuracy.png)",
        "",
        "![Reliability diagram](figures/reliability.png)",
        "",
    ]
    (DOCS / "results.md").write_text("\n".join(lines), encoding="utf-8")
