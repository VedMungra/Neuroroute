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
import { routeName, routeOrder } from "../labels";
import type { Benchmark } from "../types";
import { TOOLTIP } from "../chartTheme";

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
        The costs on this page count model tokens only. Retrieval searches our own index and has no fee; web search
        calls Tavily, free for {ws.free_per_month.toLocaleString("en-US")} searches a month, then $
        {ws.usd_per_search.toFixed(3)} a search. NeuroRoute searched on {nr.questions} of {nr.n} questions: at the
        paid rate that is <b>${withFees(nr).toFixed(6)}</b> a question, against <b>${withFees(fx).toFixed(6)}</b> for
        the fixed pipeline, which never searches.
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
          NeuroRoute against a fixed pipeline that sends every question to the large model with document search, on{" "}
          {b.n_test} questions that no part of the design saw. Every number below comes from that one run.
        </p>
      </div>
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
                      ${s.avg_cost_usd.toFixed(6)} <span className="text-slate-500">₹{(s.avg_cost_usd * 95).toFixed(4)}</span>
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
  );
}
