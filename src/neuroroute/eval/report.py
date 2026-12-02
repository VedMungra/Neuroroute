"""docs/results.json (served at /v1/benchmark), docs/results.md and the README figures."""

from __future__ import annotations

import json
from pathlib import Path

DOCS = Path("docs")
FIG = DOCS / "figures"
INR_PER_USD = 95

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
        "Latency is end-to-end, rebuilt from the recorded latency of each call.",
        "",
        f"**{results['headline']}**",
        "",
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
