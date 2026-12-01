import { useEffect, useState } from "react";
import { api, ms, usd } from "../api";
import RouteTimeline from "../components/RouteTimeline";
import type { TraceSummary } from "../types";

function selectedId(): string | null {
  const parts = window.location.hash.replace("#/", "").split("/");
  return parts[0] === "traces" && parts[1] ? parts[1] : null;
}

export default function Traces() {
  const [rows, setRows] = useState<TraceSummary[]>([]);
  const [err, setErr] = useState<string | null>(null);
  const [sel, setSel] = useState<string | null>(selectedId());
  const [detail, setDetail] = useState<TraceSummary | null>(null);

  useEffect(() => {
    const load = () => api.traces(100).then(setRows).catch((e) => setErr(e.message));
    load();
    const t = setInterval(load, 5000);
    const on = () => setSel(selectedId());
    window.addEventListener("hashchange", on);
    return () => {
      clearInterval(t);
      window.removeEventListener("hashchange", on);
    };
  }, []);

  useEffect(() => {
    if (sel) api.trace(sel).then(setDetail).catch((e) => setErr(e.message));
    else setDetail(null);
  }, [sel]);

  return (
    <div className="grid gap-6 lg:grid-cols-[1.2fr_1fr]">
      <div className="card overflow-x-auto p-0">
        {err && <div className="p-4 text-sm text-rose-700">{err}</div>}
        <table className="w-full text-sm">
          <thead className="border-b border-slate-200 bg-slate-50 text-left text-xs uppercase tracking-wide text-slate-500">
            <tr>
              <th className="px-3 py-2">Time</th>
              <th className="px-3 py-2">Query</th>
              <th className="px-3 py-2">Route</th>
              <th className="px-3 py-2 text-right">Conf.</th>
              <th className="px-3 py-2 text-right">Cost</th>
              <th className="px-3 py-2 text-right">Latency</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr
                key={r.id}
                onClick={() => (window.location.hash = `#/traces/${r.id}`)}
                className={`cursor-pointer border-b border-slate-100 hover:bg-blue-50 ${sel === r.id ? "bg-blue-50" : ""}`}
              >
                <td className="whitespace-nowrap px-3 py-2 font-mono text-xs text-slate-500">
                  {new Date(r.created_at).toLocaleTimeString()}
                </td>
                <td className="max-w-xs truncate px-3 py-2" title={r.query}>
                  {r.input_kind === "audio" && <span className="chip mr-1 bg-fuchsia-100 text-fuchsia-800">audio</span>}
                  {r.query}
                </td>
                <td className="whitespace-nowrap px-3 py-2">
                  <span className="font-medium">{r.final_route ?? "–"}</span>
                  {r.escalations > 0 && <span className="ml-1 text-xs text-amber-700">↑{r.escalations}</span>}
                  {r.fallback && <span className="ml-1 text-xs text-rose-700">fb</span>}
                  {r.cached && <span className="ml-1 text-xs text-lime-700">cache</span>}
                </td>
                <td className={`px-3 py-2 text-right font-mono text-xs ${r.low_confidence ? "text-rose-700" : ""}`}>
                  {r.confidence != null ? r.confidence.toFixed(2) : "–"}
                </td>
                <td className="px-3 py-2 text-right font-mono text-xs">{usd(r.cost_usd, 6)}</td>
                <td className="px-3 py-2 text-right font-mono text-xs">{ms(r.latency_ms)}</td>
              </tr>
            ))}
            {rows.length === 0 && !err && (
              <tr>
                <td colSpan={6} className="px-3 py-8 text-center text-slate-500">
                  No traces yet. Ask something in the Playground.
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>
      <div className="card">
        {detail ? (
          <div className="space-y-3">
            <div className="text-xs font-mono text-slate-500">{detail.id}</div>
            <div className="font-medium">{detail.query}</div>
            <div className="text-lg font-semibold">{detail.answer}</div>
            <p className="text-xs text-slate-600">{detail.reason}</p>
            <RouteTimeline steps={detail.steps ?? []} />
          </div>
        ) : (
          <p className="text-sm text-slate-500">Select a trace to see its steps.</p>
        )}
      </div>
    </div>
  );
}
