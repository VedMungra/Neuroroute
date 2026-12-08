import { useEffect, useState } from "react";
import {
  CartesianGrid,
  Legend,
  Line,
  ComposedChart,
  ResponsiveContainer,
  Scatter,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { ApiError, api, ms, pct } from "../api";
import { levelLabel, routeName, routeOrder } from "../labels";
import type { AccuracyDial, Benchmark, LiveRouter, Pricing, Thousand, ThousandResult } from "../types";
import { TOOLTIP } from "../chartTheme";

const VOLUMES: [number, string][] = [
  [100_000, "100k"],
  [1_000_000, "1M"],
  [10_000_000, "10M"],
];
const money = (x: number) => (x >= 100 ? `$${Math.round(x).toLocaleString("en-US")}` : `$${x.toFixed(2)}`);

/** Monthly cost at a chosen volume, from the measured per-question costs, and what the same
 * routing decisions would save with a pricier large model (experiments/pricing). */
export function SavingsCard({ l, p, fee, free }: { l: LiveRouter; p?: Pricing; fee: number; free: number }) {
  const [volume, setVolume] = useState(1_000_000);
  // Start on the largest multiplier up to 10x the price, or today's price.
  const [mult, setMult] = useState(() => Math.max(1, ...(p?.curve ?? []).map((c) => c.large_price_x).filter((x) => x <= 10)));
  const a = l.all;
  const nr = a.cost_usd * volume;
  const fx = a.fixed_cost_usd * volume;
  const searches = a.web_share * volume;
  const row = p?.curve.find((c) => c.large_price_x === mult);
  return (
    <div className="card space-y-3" data-testid="savings">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h3 className="text-base font-semibold">What would you save?</h3>
        <div className="flex items-center gap-1.5" role="group" aria-label="Questions a month">
          <span className="text-xs text-slate-500">Questions a month:</span>
          {VOLUMES.map(([v, label]) => (
            <button
              key={v}
              type="button"
              aria-pressed={volume === v}
              className={`chip ${volume === v ? "bg-blue-600 text-white" : "bg-slate-100 text-slate-700 hover:bg-slate-200"}`}
              onClick={() => setVolume(v)}
            >
              {label}
            </button>
          ))}
        </div>
      </div>
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
        <div>
          <div className="text-xs text-slate-500">Fixed pipeline (always the large model)</div>
          <div className="text-xl font-bold tabular-nums">{money(fx)}</div>
        </div>
        <div>
          <div className="text-xs text-slate-500">NeuroRoute</div>
          <div className="text-xl font-bold tabular-nums text-blue-900">{money(nr)}</div>
        </div>
        <div>
          <div className="text-xs text-slate-500">Saved every month</div>
          <div className="text-xl font-bold tabular-nums text-emerald-700" data-testid="saved">
            {money(fx - nr)} <span className="text-sm font-medium">({a.cost_saving.saving_pct.toFixed(0)}%)</span>
          </div>
        </div>
      </div>
      <p className="text-xs text-slate-500">
        Model tokens at today&apos;s prices, measured end to end on {a.n} held-out questions ({pct(a.accuracy, 1)} vs{" "}
        {pct(a.fixed_accuracy, 1)} accurate). Web search is extra: about {Math.round(searches).toLocaleString("en-US")}{" "}
        searches ({pct(a.web_share, 1)} of questions), free up to {free.toLocaleString("en-US")} a month, then ${fee.toFixed(3)} each (
        {money(Math.max(0, searches - free) * fee)}). They buy the news answers the fixed pipeline cannot give.
      </p>
      {p && row && (
        <div className="border-t border-slate-200 pt-3" data-testid="pricier">
          <div className="flex flex-wrap items-center gap-1.5" role="group" aria-label="Large model price">
            <span className="text-sm font-medium">With a pricier large model:</span>
            {p.curve
              .map((c) => (
                <button
                  key={c.large_price_x}
                  type="button"
                  aria-pressed={mult === c.large_price_x}
                  className={`chip ${mult === c.large_price_x ? "bg-blue-600 text-white" : "bg-slate-100 text-slate-700 hover:bg-slate-200"}`}
                  onClick={() => setMult(c.large_price_x)}
                >
                  {c.large_price_x === 1 ? "today's price" : `${c.large_price_x}× the price`}
                </button>
              ))}
          </div>
          <p className="mt-2 text-sm">
            The same routing decisions save <b className="text-emerald-700">{pct(row.saving, 0)}</b>:{" "}
            {money(row.neuroroute_usd * volume)} instead of {money(row.fixed_usd * volume)} a month. The more the large model
            costs, the more each question kept on the small model is worth.
          </p>
          <p className="text-xs text-slate-500">
            Router only (one answer per question), {p.n} held-out questions, model tokens re-priced. Accuracy was measured
            only with today&apos;s models ({p.large_model}); another large model would answer differently.
          </p>
        </div>
      )}
    </div>
  );
}

/** The accuracy dial: each bar's measured accuracy and cost (experiments/accuracy_dial). */
export function AccuracyDialCard({ d }: { d: AccuracyDial }) {
  const named = Object.fromEntries(Object.entries(d.levels).map(([k, v]) => [v.toFixed(2), k]));
  return (
    <div className="card space-y-2" data-testid="accuracy-dial">
      <h3 className="text-base font-semibold">The accuracy dial: you choose the trade-off</h3>
      <p className="text-sm text-slate-600">
        Each request can ask for Cheapest, Balanced or Careful: the confidence the router needs before it takes a cheaper
        route. Measured on {d.n} held-out questions; the fixed pipeline scores {pct(d.fixed.accuracy, 1)}.
      </p>
      <div className="overflow-x-auto">
        <table className="w-full text-sm">
          <thead className="text-left text-xs uppercase tracking-wide text-slate-500">
            <tr>
              <th className="py-1 pr-3">Setting</th>
              <th className="py-1 pr-3 text-right">Bar</th>
              <th className="py-1 pr-3 text-right">Accuracy</th>
              <th className="py-1 pr-3 text-right">Lower model cost</th>
              <th className="py-1 text-right">Small model</th>
            </tr>
          </thead>
          <tbody>
            {d.curve.map((c) => {
              const level = named[c.tau.toFixed(2)];
              return (
                <tr key={c.tau} className={`border-t border-slate-200 ${level ? "font-semibold" : "text-slate-500"}`}>
                  <td className="py-1 pr-3">{level ? levelLabel(level) : ""}</td>
                  <td className="py-1 pr-3 text-right tabular-nums">{c.tau.toFixed(2)}</td>
                  <td className="py-1 pr-3 text-right tabular-nums">{pct(c.accuracy, 1)}</td>
                  <td className="py-1 pr-3 text-right tabular-nums">{pct(c.saving_vs_fixed, 0)}</td>
                  <td className="py-1 text-right tabular-nums">{pct(c.small_share, 0)}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <p className="text-xs text-slate-500">
        Router only (one answer, no checks or escalation), so the numbers differ a little from the end-to-end headline.
        Past Balanced, more caution costs more and buys little on these questions.
      </p>
    </div>
  );
}

const LABELS: Record<string, string> = {
  always_small: "Always small",
  fixed: "Fixed pipeline (large model + documents)",
  knn: "kNN router",
  neuroroute_no_escalation: "NeuroRoute, router only",
  neuroroute: "NeuroRoute",
  oracle: "Oracle (upper bound)",
};
const COLORS: Record<string, string> = {
  always_small: "#94a3b8",
  fixed: "#f87171",
  knn: "#fbbf24",
  oracle: "#4ade80",
  neuroroute: "#60a5fa",
};

const SET_LABELS: Record<string, string> = {
  easy_test: "Easy everyday questions",
  test2: "Trivia, maths, documents",
  fresh: "First benchmark's questions (with news)",
};

const KINDS: Record<string, string> = { fact: "Trivia", math: "Maths", doc: "Documents" };

/** A saving as words: negative means NeuroRoute cost more than the fixed pipeline. */
const costWords = (pc: number) =>
  Math.abs(pc) < 2 ? "about the same" : pc > 0 ? `${pc.toFixed(0)}% lower` : `${(-pc).toFixed(0)}% higher`;

function CompareRows({ title, rows }: { title: string; rows: [string, ThousandResult][] }) {
  return (
    <div className="overflow-x-auto">
      <table className="w-full text-sm">
        <thead className="text-left text-xs uppercase tracking-wide text-slate-500">
          <tr>
            <th className="py-1 pr-3">{title}</th>
            <th className="py-1 pr-3 text-right">Questions</th>
            <th className="py-1 pr-3 text-right">NeuroRoute</th>
            <th className="py-1 pr-3 text-right">Fixed</th>
            <th className="py-1 text-right">Model cost</th>
          </tr>
        </thead>
        <tbody>
          {rows.map(([name, r]) => (
            <tr key={name} className="border-t border-slate-200">
              <td className="py-1 pr-3">{name}</td>
              <td className="py-1 pr-3 text-right tabular-nums">{r.n}</td>
              <td className="py-1 pr-3 text-right tabular-nums">{pct(r.accuracy, 1)}</td>
              <td className="py-1 pr-3 text-right tabular-nums">{pct(r.fixed_accuracy, 1)}</td>
              <td className="py-1 text-right tabular-nums">{costWords(r.cost_saving.saving_pct)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

/** The larger test: 1,000 new trivia, maths and document questions, end to end. */
export function ThousandCard({ t }: { t: Thousand }) {
  const a = t.all;
  return (
    <div className="card space-y-3" data-testid="thousand">
      <div>
        <div className="text-xs uppercase tracking-wide text-blue-700">
          A larger test · {a.n.toLocaleString("en-US")} more unseen questions, end to end
        </div>
        <div className="mt-1 text-lg font-semibold">
          {a.cost_saving.saving_pct.toFixed(0)}% lower model cost, accuracy a tie: {pct(a.accuracy, 1)} vs{" "}
          {pct(a.fixed_accuracy, 1)}
        </div>
        <p className="text-sm text-slate-600">
          McNemar p = {a.mcnemar_p.toFixed(2)} (no clear difference); cost 95% CI {a.cost_saving.ci95[0].toFixed(0)}% to{" "}
          {a.cost_saving.ci95[1].toFixed(0)}%. Equal thirds of trivia, maths and document questions; no news or easy ones.
        </p>
      </div>
      <CompareRows title="Question type" rows={Object.entries(t.by_category).map(([k, r]) => [KINDS[k] ?? k, r])} />
      <CompareRows title="Route chosen" rows={Object.entries(t.by_route).map(([k, r]) => [routeName(k), r])} />
      <p className="text-xs text-slate-500">
        Large model + documents is the fixed pipeline&apos;s own call, so extra checks on unsure questions make it dearer
        there. Costs are model tokens. Source: experiments/thousand.
      </p>
    </div>
  );
}

/** The router now live, measured end to end after the first benchmark (docs/live-router.json). */
function LiveRouterCard({ l }: { l: NonNullable<Benchmark["live_router"]> }) {
  const sets = Object.entries(l.by_set);
  const a = l.all;
  const w = l.without_current_events;
  return (
    <div className="card space-y-3" data-testid="live-router">
      <div>
        <div className="text-xs uppercase tracking-wide text-blue-700">
          Router {l.router}, live since {l.since} · {a.n} held-out questions, end to end
        </div>
        <div className="mt-1 text-lg font-semibold">
          {pct(a.accuracy, 1)} accurate vs {pct(a.fixed_accuracy, 1)} for the fixed pipeline, at{" "}
          {a.cost_saving.saving_pct.toFixed(0)}% lower model cost
        </div>
        <p className="text-sm text-slate-600">
          McNemar p = {a.mcnemar_p.toFixed(3)}; cost 95% CI {a.cost_saving.ci95[0].toFixed(0)}% to{" "}
          {a.cost_saving.ci95[1].toFixed(0)}%. Without the {a.n - w.n} current-events questions (the fixed pipeline
          cannot search the web): {pct(w.accuracy, 1)} vs {pct(w.fixed_accuracy, 1)} (p = {w.mcnemar_p.toFixed(2)}, a tie)
          at {w.cost_saving.saving_pct.toFixed(0)}% lower cost.
        </p>
      </div>
      <div className="overflow-x-auto">
        <table className="w-full text-sm">
          <thead className="text-left text-xs uppercase tracking-wide text-slate-500">
            <tr>
              <th className="py-1 pr-3">Held-out set</th>
              <th className="py-1 pr-3 text-right">Questions</th>
              <th className="py-1 pr-3 text-right">NeuroRoute</th>
              <th className="py-1 pr-3 text-right">Fixed</th>
              <th className="py-1 pr-3 text-right">Lower cost</th>
              <th className="py-1 text-right">p95 time</th>
            </tr>
          </thead>
          <tbody>
            {sets.map(([name, s]) => (
              <tr key={name} className="border-t border-slate-200">
                <td className="py-1 pr-3">{SET_LABELS[name] ?? name}</td>
                <td className="py-1 pr-3 text-right tabular-nums">{s.n}</td>
                <td className="py-1 pr-3 text-right tabular-nums">{pct(s.accuracy, 1)}</td>
                <td className="py-1 pr-3 text-right tabular-nums">{pct(s.fixed_accuracy, 1)}</td>
                <td className="py-1 pr-3 text-right tabular-nums">{s.cost_saving.saving_pct.toFixed(0)}%</td>
                <td className="py-1 text-right tabular-nums">
                  {ms(s.p95_ms)} <span className="text-slate-500">vs {ms(s.fixed_p95_ms)}</span>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="text-xs text-slate-500">
        The slow tail is the price of checking: {pct(a.escalation_rate, 1)} of answers escalated to a stronger model.{" "}
        {pct(a.web_share, 1)} used a web search. Source: {l.source}.
      </p>
    </div>
  );
}

/** Two honest readings of the headline: the result without current events (the fixed
 * pipeline has no web search), and what the confidence checks added over the router alone. */
function Breakdown({ b }: { b: NonNullable<Benchmark["breakdown"]> }) {
  const w = b.without_current;
  const nr = w.strategies.neuroroute;
  const fx = w.strategies.fixed;
  return (
    <div className="grid gap-4 md:grid-cols-2">
      {nr && fx && (
        <div className="card text-sm" data-testid="without-current">
          <h3 className="mb-1 font-semibold">Without current events ({w.n} questions)</h3>
          <p className="text-slate-600">
            The fixed pipeline has no web search. Leaving those questions out: NeuroRoute <b>{pct(nr.accuracy, 1)}</b> vs
            fixed <b>{pct(fx.accuracy, 1)}</b> (McNemar p = {w.mcnemar.p_value.toFixed(2)}), at{" "}
            <b>{w.cost_saving.saving_pct.toFixed(0)}% lower cost</b> (95% CI {w.cost_saving.ci95[0].toFixed(0)}% to{" "}
            {w.cost_saving.ci95[1].toFixed(0)}%).
          </p>
        </div>
      )}
      {b.checks && (
        <div className="card text-sm" data-testid="checks">
          <h3 className="mb-1 font-semibold">What the confidence checks added</h3>
          <p className="text-slate-600">
            Against the router alone on the same {b.checks.n} questions: {b.checks.fixed_by_checks} answers fixed,{" "}
            {b.checks.broken_by_checks} broken, {b.checks.escalated} escalated, cost{" "}
            {b.checks.extra_cost_pct >= 0 ? "+" : ""}
            {b.checks.extra_cost_pct.toFixed(0)}%.
          </p>
        </div>
      )}
      {b.web_search && <WebSearchFees ws={b.web_search} />}
    </div>
  );
}

/** The measured costs are model tokens only; Tavily charges per web search above its free plan. */
function WebSearchFees({ ws }: { ws: NonNullable<NonNullable<Benchmark["breakdown"]>["web_search"]> }) {
  const nr = ws.strategies.neuroroute;
  const fx = ws.strategies.fixed;
  if (!nr || !fx) return null;
  const withFees = (s: typeof nr) => s.avg_cost_usd + (ws.usd_per_search * s.questions) / s.n;
  return (
    <div className="card text-sm md:col-span-2" data-testid="web-search-fees">
      <h3 className="mb-1 font-semibold">Web search fees</h3>
      <p className="text-slate-600">
        Costs above are model tokens only. Web search (Tavily): {ws.free_per_month.toLocaleString("en-US")} free a month, then $
        {ws.usd_per_search.toFixed(3)} each. NeuroRoute searched on {nr.questions} of {nr.n} questions:{" "}
        <b>${withFees(nr).toFixed(6)}</b> a question with fees, vs <b>${withFees(fx).toFixed(6)}</b> for the fixed pipeline.
      </p>
    </div>
  );
}

export default function BenchmarkPage() {
  const [b, setB] = useState<Benchmark | null>(null);
  const [err, setErr] = useState<{ msg: string; missing: boolean } | null>(null);

  useEffect(() => {
    api.benchmark().then(setB).catch((e) => setErr({ msg: e.message, missing: e instanceof ApiError && e.status === 404 }));
  }, []);

  if (err)
    return (
      <div className="card text-sm">
        {err.missing ? (
          <>
            No benchmark yet. Run <code className="rounded bg-slate-100 px-1">uv run neuroroute-eval benchmark</code> after
            the oracle run, training and calibration.
          </>
        ) : (
          <span className="text-rose-700">{err.msg}</span>
        )}
      </div>
    );
  if (!b) return <div className="text-sm text-slate-500">Loading…</div>;

  const sweep = b.sweep.map((s) => ({ x: s.avg_cost_usd * 1000, y: 100 * s.accuracy, tau: s.tau }));
  const points = Object.entries(b.strategies)
    .filter(([k]) => k in COLORS)
    .map(([k, s]) => ({ k, x: s.avg_cost_usd * 1000, y: 100 * s.accuracy }));
  const sig = b.significance;

  const nr = b.strategies.neuroroute;
  const fx = b.strategies.fixed;
  const gain = nr && fx ? 100 * (nr.accuracy - fx.accuracy) : null;
  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-lg font-semibold">Benchmark</h1>
        <p className="text-sm text-slate-600">
          NeuroRoute against a fixed pipeline (always the large model with documents), on questions it never saw.
        </p>
      </div>
      {b.live_router && <LiveRouterCard l={b.live_router} />}
      {b.thousand && <ThousandCard t={b.thousand} />}
      {b.live_router && (
        <SavingsCard
          l={b.live_router}
          p={b.pricing}
          fee={b.breakdown?.web_search?.usd_per_search ?? 0}
          free={b.breakdown?.web_search?.free_per_month ?? 0}
        />
      )}
      {b.accuracy_dial && <AccuracyDialCard d={b.accuracy_dial} />}
      <details open={!b.live_router} className="card" data-testid="first-benchmark">
        <summary className="cursor-pointer text-base font-semibold">
          Earlier benchmark: router v1, {b.date}, {b.n_test} questions
          <span className="ml-2 text-sm font-normal text-slate-500">full tables, chart and significance tests</span>
        </summary>
        <div className="mt-4 space-y-6">
      <div className="grid grid-cols-2 gap-3 md:grid-cols-4" data-testid="benchmark-summary">
        {[
          [gain != null ? `${gain >= 0 ? "+" : ""}${gain.toFixed(1)} pts` : "–", "more accurate than the fixed pipeline", `p = ${sig.mcnemar.p_value.toFixed(3)}`],
          [`${sig.cost_saving.saving_pct.toFixed(0)}%`, "lower model cost per question", `95% CI ${sig.cost_saving.ci95[0].toFixed(0)}–${sig.cost_saving.ci95[1].toFixed(0)}%`],
          [nr ? pct(nr.large_calls_rate) : "–", "of questions used the large model", fx ? `fixed pipeline: ${pct(fx.large_calls_rate)}` : ""],
          [b.calibration.ece.toFixed(3), "calibration error of the confidence", "lower is better; 0 is perfect"],
        ].map(([big, label, sub]) => (
          <div key={label} className="card p-4">
            <div className="text-2xl font-bold tabular-nums text-blue-900">{big}</div>
            <div className="text-sm text-slate-700">{label}</div>
            <div className="mt-0.5 text-xs text-slate-500">{sub}</div>
          </div>
        ))}
      </div>
      <div className="card border-blue-200 bg-blue-50">
        <div className="text-xs uppercase tracking-wide text-blue-700">
          Held-out {b.split === "fresh" ? "fresh test" : "test"} split · {b.n_test} queries · {b.date}
        </div>
        <div className="mt-1 text-lg font-semibold text-blue-950">{b.headline}</div>
        {(b.notes ?? []).map((n) => (
          <p key={n} className="mt-2 border-t border-blue-200 pt-2 text-sm text-blue-900" data-testid="benchmark-note">
            {n.replace(/\*\*/g, "")}
          </p>
        ))}
      </div>

      {b.breakdown && <Breakdown b={b.breakdown} />}

      <div className="card overflow-x-auto p-0">
        <table className="w-full text-sm">
          <thead className="border-b border-slate-200 bg-slate-50 text-left text-xs uppercase tracking-wide text-slate-500">
            <tr>
              <th className="px-3 py-2">Strategy</th>
              <th className="px-3 py-2 text-right">Accuracy</th>
              <th className="px-3 py-2 text-right">Avg cost / query</th>
              <th className="px-3 py-2 text-right">p50</th>
              <th className="px-3 py-2 text-right">p95</th>
              <th className="px-3 py-2 text-right">Large-model calls</th>
            </tr>
          </thead>
          <tbody>
            {Object.keys(LABELS)
              .filter((k) => b.strategies[k])
              .map((k) => {
                const s = b.strategies[k];
                return (
                  <tr key={k} className={`border-b border-slate-100 ${k === "neuroroute" ? "bg-blue-50/60 font-semibold" : ""}`}>
                    <td className="px-3 py-2">{LABELS[k]}</td>
                    <td className="px-3 py-2 text-right tabular-nums">{pct(s.accuracy, 1)}</td>
                    <td className="px-3 py-2 text-right font-mono text-xs">
                      ${s.avg_cost_usd.toFixed(6)}
                    </td>
                    <td className="px-3 py-2 text-right font-mono text-xs">{ms(s.p50_ms)}</td>
                    <td className="px-3 py-2 text-right font-mono text-xs">{ms(s.p95_ms)}</td>
                    <td className="px-3 py-2 text-right tabular-nums">{pct(s.large_calls_rate)}</td>
                  </tr>
                );
              })}
          </tbody>
        </table>
      </div>

      <div className="grid gap-6 grid-cols-1 lg:grid-cols-[minmax(0,1.6fr)_minmax(0,1fr)]">
        <div className="card">
          <h3 className="mb-2 text-sm font-semibold">Cost vs accuracy (τ sweep)</h3>
          <ResponsiveContainer width="100%" height={340}>
            <ComposedChart margin={{ left: 0, right: 20, top: 10, bottom: 20 }}>
              <CartesianGrid stroke="#242c3b" />
              <XAxis
                type="number"
                dataKey="x"
                fontSize={11}
                label={{ value: "avg cost per query (USD × 10⁻³)", position: "insideBottom", offset: -10, fontSize: 11 }}
                domain={["auto", "auto"]}
              />
              <YAxis type="number" dataKey="y" unit="%" fontSize={11} domain={["auto", "auto"]} />
              <Tooltip formatter={(v) => Number(v).toFixed(3)} contentStyle={TOOLTIP} />
              <Legend verticalAlign="top" height={30} wrapperStyle={{ fontSize: 11 }} />
              <Line data={sweep} dataKey="y" name="NeuroRoute τ sweep" stroke="#93c5fd" dot={{ r: 3 }} type="monotone" />
              {points.map((p) => (
                <Scatter key={p.k} data={[p]} name={LABELS[p.k]} fill={COLORS[p.k]} shape={p.k === "oracle" ? "star" : p.k === "fixed" ? "diamond" : "circle"} />
              ))}
            </ComposedChart>
          </ResponsiveContainer>
        </div>
        <div className="card space-y-3 text-sm">
          <h3 className="font-semibold">Significance</h3>
          <p>
            McNemar exact test vs the fixed pipeline: <b>p = {sig.mcnemar.p_value.toFixed(3)}</b> (NeuroRoute only right on{" "}
            {sig.mcnemar.a_only_correct}, fixed only right on {sig.mcnemar.b_only_correct}).
          </p>
          <p>
            Cost saving: <b>{sig.cost_saving.saving_pct.toFixed(1)}%</b>, bootstrap 95% CI {sig.cost_saving.ci95[0].toFixed(1)}% to{" "}
            {sig.cost_saving.ci95[1].toFixed(1)}%.
          </p>
          <p>
            p95 latency reduction: <b>{sig.p95_latency.reduction_pct.toFixed(1)}%</b>, 95% CI {sig.p95_latency.ci95[0].toFixed(1)}% to{" "}
            {sig.p95_latency.ci95[1].toFixed(1)}%.
          </p>
          <p>
            Expected calibration error: <b>{b.calibration.ece.toFixed(3)}</b> at τ = {b.tau}, accept = {b.accept}.
          </p>
          <h3 className="pt-2 font-semibold">Which route answered</h3>
          {Object.entries(b.route_mix)
            .sort(([a], [c]) => routeOrder(a) - routeOrder(c))
            .map(([r, v]) => (
              <div key={r} className="flex items-center gap-2" title={r}>
                <span className="w-40 shrink-0 text-xs">{routeName(r)}</span>
                <div className="h-2 flex-1 rounded bg-slate-100">
                  <div className="h-2 rounded bg-blue-500" style={{ width: `${100 * v}%` }} />
                </div>
                <span className="w-10 text-right text-xs tabular-nums">{pct(v)}</span>
              </div>
            ))}
        </div>
      </div>
        </div>
      </details>
    </div>
  );
}
