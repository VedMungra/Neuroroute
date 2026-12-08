import { useEffect, useState } from "react";
import { api, inr, ms, usd } from "../api";
import RouteTimeline from "../components/RouteTimeline";
import { COMPLEXITY_HELP, COMPLEXITY_STYLE, routeName } from "../labels";
import type { TraceSummary } from "../types";

function selectedId(): string | null {
  const parts = window.location.hash.replace("#/", "").split("/");
  return parts[0] === "traces" && parts[1] ? parts[1] : null;
}

function when(iso: string): string {
  const d = new Date(iso);
  const today = new Date().toDateString() === d.toDateString();
  return today
    ? d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" })
    : d.toLocaleString([], { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" });
}

const confText = (r: TraceSummary) => (r.confidence != null ? `${Math.round(100 * r.confidence)}%` : "not checked");

function Flags({ r }: { r: TraceSummary }) {
  return (
    <>
      {r.status !== "ok" && <span className="chip bg-rose-100 text-rose-800">failed</span>}
      {r.input_kind === "audio" && <span className="chip bg-fuchsia-100 text-fuchsia-800">audio</span>}
      {r.input_kind === "image" && <span className="chip bg-violet-100 text-violet-800">image</span>}
      {r.cached && <span className="chip bg-lime-100 text-lime-900">cache hit</span>}
      {r.escalations > 0 && (
        <span className="chip bg-amber-100 text-amber-900">
          {r.escalations} escalation{r.escalations > 1 ? "s" : ""}
        </span>
      )}
      {r.fallback && <span className="chip bg-rose-100 text-rose-800">fallback</span>}
      {r.low_confidence && r.status === "ok" && <span className="chip bg-rose-100 text-rose-800">low confidence</span>}
    </>
  );
}

function Row({ r, selected }: { r: TraceSummary; selected: boolean }) {
  return (
    <li>
      <a
        href={`#/traces/${r.id}`}
        aria-current={selected ? "true" : undefined}
        className={`block border-b border-slate-100 px-3 py-2.5 hover:bg-blue-50 ${selected ? "bg-blue-50" : ""}`}
      >
        <div className="flex items-start gap-3">
          <div className="min-w-0 flex-1 truncate text-sm font-medium" title={r.query}>
            {r.query || <span className="text-slate-400">(empty)</span>}
          </div>
          <div className="shrink-0 font-mono text-xs text-slate-600">{usd(r.cost_usd, 6)}</div>
        </div>
        <div className="mt-1 flex flex-wrap items-center gap-x-2 gap-y-1 text-xs text-slate-500">
          <span className="font-mono">{when(r.created_at)}</span>
          <span>·</span>
          <span>{r.final_route ? routeName(r.final_route) : r.mode === "auto" ? "no answer" : routeName(r.mode)}</span>
          <span>·</span>
          <span className={r.low_confidence ? "text-rose-700" : ""}>{confText(r)}</span>
          <span>·</span>
          <span className="font-mono">{ms(r.latency_ms)}</span>
          <Flags r={r} />
        </div>
      </a>
    </li>
  );
}

function Detail({ t }: { t: TraceSummary }) {
  const decision = (t.steps ?? []).find((s) => s.kind === "route" && s.name === "decision");
  const complexity = (decision?.detail as { complexity?: string } | null)?.complexity;
  return (
    <div className="space-y-4">
      <div>
        <div className="text-xs font-medium uppercase tracking-wide text-slate-500">Question</div>
        <div className="mt-0.5 font-medium">{t.query}</div>
      </div>
      <div>
        <div className="text-xs font-medium uppercase tracking-wide text-slate-500">Answer</div>
        <div className="mt-0.5 break-words text-lg font-semibold">{t.answer || <span className="text-slate-400">no answer</span>}</div>
      </div>
      <div className="flex flex-wrap gap-1.5">
        {complexity && (
          <span className={`chip ${COMPLEXITY_STYLE[complexity] ?? "bg-slate-100"}`} title={COMPLEXITY_HELP[complexity]}>
            complexity: {complexity}
          </span>
        )}
        <Flags r={t} />
      </div>
      <dl className="grid grid-cols-2 gap-2 text-sm sm:grid-cols-4">
        {[
          ["Answered by", routeName(t.final_route)],
          ["Cost", `${usd(t.cost_usd, 6)} · ${inr(t.cost_usd)}`],
          ["Time", ms(t.latency_ms)],
          ["Confidence", confText(t)],
        ].map(([k, v]) => (
          <div key={k} className="rounded-lg bg-slate-50 p-2">
            <dt className="text-[11px] font-medium uppercase tracking-wide text-slate-500">{k}</dt>
            <dd className="mt-0.5 font-semibold">{v}</dd>
          </div>
        ))}
      </dl>
      <p className="text-xs text-slate-600">
        <span className="font-medium text-slate-700">Why: </span>
        {t.reason}
      </p>
      <div>
        <h3 className="mb-2 text-sm font-semibold">Every step it took</h3>
        <RouteTimeline steps={t.steps ?? []} />
      </div>
      <div className="font-mono text-[11px] text-slate-400">trace {t.id}</div>
    </div>
  );
}

export default function Traces() {
  const [rows, setRows] = useState<TraceSummary[]>([]);
  const [err, setErr] = useState<string | null>(null);
  const [sel, setSel] = useState<string | null>(selectedId());
  const [detail, setDetail] = useState<TraceSummary | null>(null);
  const [filter, setFilter] = useState("");
  const [clearing, setClearing] = useState(false);
  const [cleared, setCleared] = useState<string | null>(null);

  const load = () =>
    api
      .traces(100)
      .then((r) => {
        setRows(r);
        setErr(null);
      })
      .catch((e) => setErr(e.message));

  /** Drop the cached answers to this browser's own questions, then reload the list. */
  const clearAndReload = async () => {
    setClearing(true);
    setCleared(null);
    try {
      const r = await api.clearMyCache();
      setCleared(
        r.cleared
          ? `Cleared ${r.cleared} cached answer${r.cleared === 1 ? "" : "s"}: asking again routes afresh.`
          : "Nothing cached for your questions.",
      );
      await load();
    } catch (e) {
      setCleared(`Couldn't clear: ${(e as Error).message}`);
    } finally {
      setClearing(false);
    }
  };

  /** Delete this browser's traces after a confirmation: they cannot be brought back. */
  const clearTraces = async () => {
    if (!window.confirm("Delete all your traces from this browser? This cannot be undone.")) return;
    setClearing(true);
    setCleared(null);
    try {
      const r = await api.clearMyTraces();
      setCleared(`Deleted ${r.deleted} trace${r.deleted === 1 ? "" : "s"}.`);
      window.location.hash = "#/traces";
      setSel(null);
      await load();
    } catch (e) {
      setCleared(`Couldn't delete: ${(e as Error).message}`);
    } finally {
      setClearing(false);
    }
  };

  useEffect(() => {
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
    setDetail(null);
    if (sel) api.trace(sel).then(setDetail).catch((e) => setErr(e.message));
  }, [sel]);

  const shown = filter.trim() ? rows.filter((r) => r.query.toLowerCase().includes(filter.trim().toLowerCase())) : rows;

  return (
    <div className="space-y-4">
      <div className={`flex flex-wrap items-start justify-between gap-3 ${sel ? "hidden lg:flex" : ""}`}>
        <div>
          <h1 className="text-lg font-semibold">Traces</h1>
          <p className="text-sm text-slate-600">
            Your questions from this browser, newest first. Select one to see its steps.
          </p>
          {cleared && (
            <p className="mt-1 text-xs text-emerald-800" role="status" data-testid="cache-cleared">
              {cleared}
            </p>
          )}
        </div>
        <div className="flex flex-wrap gap-2">
          <button
            type="button"
            className="btn btn-ghost px-3 py-1.5"
            disabled={clearing}
            onClick={clearAndReload}
            title="Remove the cached answers to the questions you asked, so asking them again is routed and answered afresh"
          >
            {clearing ? "Working…" : "Clear my cache & reload"}
          </button>
          <button
            type="button"
            className="btn border border-rose-300 px-3 py-1.5 text-rose-700 hover:bg-rose-50"
            disabled={clearing || rows.length === 0}
            onClick={clearTraces}
            title="Delete every trace from this browser"
          >
            Clear my traces
          </button>
        </div>
      </div>
      <div className="grid items-start gap-6 grid-cols-1 lg:grid-cols-[minmax(0,1.1fr)_minmax(0,1fr)]">
        <div className={`card p-0 ${sel ? "hidden lg:block" : ""}`}>
          <div className="flex items-center gap-2 border-b border-slate-200 p-2">
            <input
              type="search"
              value={filter}
              onChange={(e) => setFilter(e.target.value)}
              placeholder="Filter by question…"
              aria-label="Filter traces by question"
              className="min-w-0 flex-1 rounded-md border border-slate-300 px-2 py-1.5 text-sm outline-none focus:border-blue-500 focus:ring-2 focus:ring-blue-100"
            />
            <span className="shrink-0 text-xs text-slate-500">
              {shown.length} of {rows.length}
            </span>
          </div>
          {err && <div className="p-3 text-sm text-rose-700">Couldn't load traces: {err}</div>}
          <ul className="lg:max-h-[70vh] lg:overflow-y-auto">
            {shown.map((r) => (
              <Row key={r.id} r={r} selected={sel === r.id} />
            ))}
          </ul>
          {rows.length === 0 && !err && (
            <div className="px-3 py-8 text-center text-sm text-slate-500">
              No questions from this browser yet. Ask something in the{" "}
              <a className="text-blue-700 underline" href="#/playground">
                Playground
              </a>
              .
            </div>
          )}
          {rows.length > 0 && shown.length === 0 && (
            <div className="px-3 py-6 text-center text-sm text-slate-500">No question matches “{filter}”.</div>
          )}
        </div>
        <div className={`card ${sel ? "" : "hidden lg:block"}`}>
          {sel && (
            <a href="#/traces" className="mb-3 inline-block text-sm text-blue-700 hover:underline lg:hidden">
              ← All traces
            </a>
          )}
          {detail ? (
            <Detail t={detail} />
          ) : sel ? (
            <p className="text-sm text-slate-500">Loading…</p>
          ) : (
            <p className="text-sm text-slate-500">Select a trace to see its route, cost, confidence and every step.</p>
          )}
        </div>
      </div>
    </div>
  );
}
