import { useEffect, useState } from "react";
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api, ms, pct, usd } from "../api";
import { StatCard } from "../components/Widgets";
import { routeName, routeOrder } from "../labels";
import type { Metrics } from "../types";
import { TOOLTIP } from "../chartTheme";

export default function MetricsPage() {
  const [m, setM] = useState<Metrics | null>(null);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    const load = () => api.metrics().then(setM).catch((e) => setErr(e.message));
    load();
    const t = setInterval(load, 5000);
    return () => clearInterval(t);
  }, []);

  if (err) return <div className="card text-sm text-rose-700">{err}</div>;
  if (!m) return <div className="text-sm text-slate-500">Loading…</div>;
  if (m.requests === 0)
    return (
      <div className="card text-sm text-slate-500">
        No requests yet. Ask something in the{" "}
        <a className="text-blue-700 underline" href="#/playground">
          Playground
        </a>{" "}
        and the numbers appear here.
      </div>
    );
  if (!m.answered)
    return (
      <div className="card border-rose-200 bg-rose-50 text-sm text-rose-800">
        {m.requests} request{m.requests > 1 ? "s" : ""}, none answered. Check the API keys in .env and the
        provider status on /health.
      </div>
    );

  const mix = Object.entries(m.route_mix ?? {})
    .sort(([a], [b]) => routeOrder(a) - routeOrder(b))
    .map(([route, share]) => ({ route: routeName(route), share: 100 * share }));
  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-lg font-semibold">Metrics</h1>
        <p className="text-sm text-slate-600">
          Live numbers from the last {m.requests.toLocaleString("en-US")} requests to this server, updated every 5 seconds.
          Costs include model calls and web search fees.
        </p>
      </div>
      {m.benchmark_headline && (
        <div className="card border-blue-200 bg-blue-50 text-sm text-blue-900">
          <b>Benchmark:</b> {m.benchmark_headline}{" "}
          <a className="whitespace-nowrap font-medium underline" href="#/benchmark">
            See the details →
          </a>
        </div>
      )}
      <div className="grid grid-cols-2 gap-4 md:grid-cols-4">
        <StatCard
          label="Requests"
          value={String(m.requests)}
          sub={m.errors ? `${m.errors} failed (${pct(m.error_rate)})` : "none failed"}
        />
        <StatCard
          label="Cost saved"
          value={m.cost_saved_pct != null ? `${m.cost_saved_pct}%` : "–"}
          sub={`${usd(m.cost_saved_usd, 4)} less than sending every question to the large model (estimate)`}
        />
        <StatCard label="Typical time" value={ms(m.p50_ms)} sub="median (p50) time to answer" />
        <StatCard label="Slow-case time" value={ms(m.p95_ms)} sub="95% of answers were faster (p95)" />
        <StatCard label="Large model avoided" value={pct(m.large_avoided_rate)} sub="answered without the large model" />
        <StatCard label="Escalation rate" value={pct(m.escalation_rate)} sub="moved up to a stronger model" />
        <StatCard label="Cache hit rate" value={pct(m.cache_hit_rate)} sub="repeat questions answered for free" />
        <StatCard label="Avg cost / question" value={usd(m.avg_cost_usd, 6)} sub={`≈ ₹${((m.avg_cost_usd ?? 0) * 95).toFixed(4)}`} />
      </div>
      <div className="card">
        <h3 className="text-sm font-semibold">Which route answered</h3>
        <p className="mb-3 text-xs text-slate-500">Share of answered questions per route. Cheap routes on the left.</p>
        <ResponsiveContainer width="100%" height={260}>
          <BarChart data={mix} margin={{ left: 0, right: 10 }}>
            <CartesianGrid vertical={false} stroke="#242c3b" />
            <XAxis dataKey="route" fontSize={11} interval={0} angle={-20} textAnchor="end" height={60} />
            <YAxis unit="%" fontSize={12} />
            <Tooltip formatter={(v) => `${Number(v).toFixed(1)}%`} contentStyle={TOOLTIP} cursor={{ fill: "rgb(255 255 255 / 0.04)" }} />
            <Bar dataKey="share" fill="#3b82f6" radius={[4, 4, 0, 0]} />
          </BarChart>
        </ResponsiveContainer>
      </div>
      {m.fallbacks_by_provider && Object.keys(m.fallbacks_by_provider).length > 0 && (
        <div className="card text-sm">
          <h3 className="mb-2 font-semibold">Provider fallbacks</h3>
          <p className="mb-2 text-xs text-slate-500">Times a backup model answered because a provider failed.</p>
          {Object.entries(m.fallbacks_by_provider).map(([p, n]) => (
            <div key={p}>
              {p}: {n}
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
