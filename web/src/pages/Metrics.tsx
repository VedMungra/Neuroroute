import { useEffect, useState } from "react";
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api, ms, pct, usd } from "../api";
import { StatCard } from "../components/Widgets";
import type { Metrics } from "../types";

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
  if (m.requests === 0) return <div className="card text-sm text-slate-500">No requests yet.</div>;
  if (!m.answered)
    return (
      <div className="card border-rose-200 bg-rose-50 text-sm text-rose-800">
        {m.requests} request{m.requests > 1 ? "s" : ""}, none answered. Check the API keys in .env and the
        provider status on /health.
      </div>
    );

  const mix = Object.entries(m.route_mix ?? {}).map(([route, share]) => ({ route, share: 100 * share }));
  return (
    <div className="space-y-6">
      {m.benchmark_headline && (
        <div className="card border-blue-200 bg-blue-50 text-sm text-blue-900">
          <b>Benchmark:</b> {m.benchmark_headline}
        </div>
      )}
      <div className="grid grid-cols-2 gap-4 md:grid-cols-4">
        <StatCard
          label="Requests"
          value={String(m.requests)}
          sub={m.errors ? `${m.errors} failed (${pct(m.error_rate)})` : "most recent window"}
        />
        <StatCard
          label="Cost saved"
          value={m.cost_saved_pct != null ? `${m.cost_saved_pct}%` : "–"}
          sub={`${usd(m.cost_saved_usd, 4)} vs fixed pipeline (estimate)`}
        />
        <StatCard label="p50 latency" value={ms(m.p50_ms)} />
        <StatCard label="p95 latency" value={ms(m.p95_ms)} />
        <StatCard label="Large model avoided" value={pct(m.large_avoided_rate)} />
        <StatCard label="Escalation rate" value={pct(m.escalation_rate)} />
        <StatCard label="Cache hit rate" value={pct(m.cache_hit_rate)} />
        <StatCard label="Avg cost / query" value={usd(m.avg_cost_usd, 6)} />
      </div>
      <div className="card">
        <h3 className="mb-3 text-sm font-semibold">Route mix (route that answered)</h3>
        <ResponsiveContainer width="100%" height={260}>
          <BarChart data={mix} margin={{ left: 0, right: 10 }}>
            <CartesianGrid vertical={false} stroke="#e2e8f0" />
            <XAxis dataKey="route" fontSize={12} />
            <YAxis unit="%" fontSize={12} />
            <Tooltip formatter={(v) => `${Number(v).toFixed(1)}%`} />
            <Bar dataKey="share" fill="#2563eb" radius={[4, 4, 0, 0]} />
          </BarChart>
        </ResponsiveContainer>
      </div>
      {m.fallbacks_by_provider && Object.keys(m.fallbacks_by_provider).length > 0 && (
        <div className="card text-sm">
          <h3 className="mb-2 font-semibold">Provider fallbacks</h3>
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
