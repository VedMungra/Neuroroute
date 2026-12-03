import { useEffect, useRef, useState } from "react";
import { api, inr, ms, usd } from "../api";
import RouteTimeline from "../components/RouteTimeline";
import { ConfidenceMeter, RouterProbs } from "../components/Widgets";
import type { Answer, AppConfig } from "../types";

const DEMOS: { label: string; query: string }[] = [
  { label: "Simple fact", query: "What is the capital of Australia?" },
  {
    label: "Math",
    query:
      "A bakery sells 48 muffins in the morning and three times as many in the afternoon. Each muffin costs $2.50. How much money did the bakery make?",
  },
  // A question about an indexed passage, so the router picks retrieval.
  { label: "Document", query: "How did Genghis Khan observe the surrender terms after Samarkand fell?" },
  { label: "Current events", query: "Who won the most recent Formula 1 drivers' championship?" },
  {
    label: "Hard",
    query:
      "If a train leaves at 14:35 and the trip takes 3 hours 50 minutes with a 25-minute delay, and the clocks go back one hour during the journey, what time does it arrive by the local clock?",
  },
];

const COMPLEXITY_STYLE: Record<string, string> = {
  easy: "bg-emerald-100 text-emerald-800",
  moderate: "bg-sky-100 text-sky-800",
  "high-risk": "bg-amber-100 text-amber-900",
};

const COMPLEXITY_HELP: Record<string, string> = {
  easy: "The small model alone is predicted to succeed",
  moderate: "A confident route needs retrieval, web search or the large model",
  "high-risk": "No route reaches τ, so the full confidence check runs",
};

/** The model/tool graph for this request: the chosen route, then the rungs it escalates to.
 * The rung that produced the answer is highlighted; later rungs run only if needed. */
function PlannedPath({ plan, final }: { plan: string[]; final: string | null }) {
  return (
    <div className="text-xs text-slate-600" data-testid="planned-path">
      <span className="font-medium text-slate-500">planned path: </span>
      {plan.map((p, i) => (
        <span key={p}>
          {i > 0 && <span className="text-slate-400"> → </span>}
          <span className={p === final ? "rounded bg-blue-50 px-1 font-semibold text-blue-800" : ""}>{p}</span>
        </span>
      ))}
      {plan.length > 1 && <span className="text-slate-400"> · later steps run only if the confidence check fails</span>}
    </div>
  );
}

export default function Playground() {
  const [cfg, setCfg] = useState<AppConfig | null>(null);
  const [query, setQuery] = useState("");
  const [mode, setMode] = useState("auto");
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [res, setRes] = useState<Answer | null>(null);
  const [recording, setRecording] = useState(false);
  const rec = useRef<MediaRecorder | null>(null);
  const chunks = useRef<Blob[]>([]);

  useEffect(() => {
    api.config().then(setCfg).catch(() => setCfg(null));
  }, []);

  async function run(fn: () => Promise<Answer>) {
    setBusy(true);
    setErr(null);
    try {
      setRes(await fn());
    } catch (e) {
      setErr((e as Error).message);
    } finally {
      setBusy(false);
    }
  }

  async function toggleRecord() {
    if (recording) {
      rec.current?.stop();
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const r = new MediaRecorder(stream);
      chunks.current = [];
      r.ondataavailable = (e) => chunks.current.push(e.data);
      r.onstop = () => {
        stream.getTracks().forEach((t) => t.stop());
        setRecording(false);
        const blob = new Blob(chunks.current, { type: r.mimeType || "audio/webm" });
        run(() => api.answerAudio(blob, mode));
      };
      rec.current = r;
      r.start();
      setRecording(true);
    } catch (e) {
      setErr(`microphone: ${(e as Error).message}`);
    }
  }

  const accept = cfg?.accept ?? 0.75;
  return (
    <div className="grid gap-6 lg:grid-cols-[1fr_1.1fr]">
      <section className="space-y-4">
        <div className="card space-y-3">
          <textarea
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && (e.metaKey || e.ctrlKey) && query.trim()) run(() => api.answer(query, mode));
            }}
            rows={4}
            placeholder="Ask anything, or record a question…"
            className="w-full resize-y rounded-lg border border-slate-300 p-3 text-sm outline-none focus:border-blue-500 focus:ring-2 focus:ring-blue-100"
          />
          <div className="flex flex-wrap items-center gap-2">
            <select
              value={mode}
              onChange={(e) => setMode(e.target.value)}
              className="rounded-lg border border-slate-300 bg-white px-2 py-2 text-sm"
              title="auto = learned router; fixed = always large + RAG; or force a route"
            >
              {(cfg?.modes ?? ["auto", "fixed"]).map((m) => (
                <option key={m} value={m}>
                  {m === "auto" ? "auto (router)" : m === "fixed" ? "fixed pipeline" : `force: ${m}`}
                </option>
              ))}
            </select>
            <button
              className="btn bg-blue-600 text-white hover:bg-blue-700"
              disabled={busy || !query.trim()}
              onClick={() => run(() => api.answer(query, mode))}
            >
              {busy ? "Routing…" : "Ask"}
            </button>
            <button
              className={`btn border ${recording ? "border-rose-300 bg-rose-50 text-rose-700" : "border-slate-300 bg-white hover:bg-slate-50"}`}
              disabled={busy && !recording}
              onClick={toggleRecord}
            >
              <span className={`h-2.5 w-2.5 rounded-full ${recording ? "animate-pulse bg-rose-600" : "bg-slate-400"}`} />
              {recording ? "Stop" : "Record"}
            </button>
          </div>
          <div className="flex flex-wrap gap-1.5">
            {DEMOS.map((d) => (
              <button
                key={d.label}
                className="chip bg-slate-100 text-slate-700 hover:bg-slate-200"
                onClick={() => setQuery(d.query)}
              >
                {d.label}
              </button>
            ))}
          </div>
          {cfg && (
            <div className="text-xs text-slate-500">
              router: <b>{cfg.router}</b> · τ {cfg.tau} · confidence {cfg.calibrated ? "calibrated" : "uncalibrated"}
            </div>
          )}
        </div>

        {err && <div className="card border-rose-200 bg-rose-50 text-sm text-rose-800">{err}</div>}

        {res && (
          <div className="card space-y-4">
            {res.transcript && (
              <div className="text-xs text-slate-500">
                heard: <span className="italic">“{res.transcript}”</span>
              </div>
            )}
            <div>
              <div className="text-xs font-medium uppercase tracking-wide text-slate-500">Answer</div>
              <div className="mt-1 text-xl font-semibold">{res.answer || <span className="text-slate-400">no answer</span>}</div>
            </div>
            <div className="flex flex-wrap gap-1.5">
              {res.complexity && (
                <span className={`chip ${COMPLEXITY_STYLE[res.complexity] ?? "bg-slate-100"}`} title={COMPLEXITY_HELP[res.complexity]}>
                  complexity: {res.complexity}
                </span>
              )}
              <span className="chip bg-blue-100 text-blue-800">route: {res.route}</span>
              {res.final_route !== res.route && <span className="chip bg-amber-100 text-amber-900">answered by: {res.final_route}</span>}
              {res.escalations > 0 && <span className="chip bg-amber-100 text-amber-900">{res.escalations} escalation{res.escalations > 1 ? "s" : ""}</span>}
              {res.low_confidence && <span className="chip bg-rose-100 text-rose-800">low confidence</span>}
              {res.fallback && <span className="chip bg-rose-100 text-rose-800">provider fallback</span>}
              {res.cached && <span className="chip bg-lime-100 text-lime-900">cache hit</span>}
              {!res.used_large && <span className="chip bg-emerald-100 text-emerald-800">no large model</span>}
            </div>
            {res.plan && res.plan.length > 0 && <PlannedPath plan={res.plan} final={res.final_route} />}
            <ConfidenceMeter value={res.confidence} accept={accept} />
            <div className="grid grid-cols-3 gap-3 text-center">
              <div className="rounded-lg bg-slate-50 p-2">
                <div className="text-xs text-slate-500">cost</div>
                <div className="font-mono text-sm font-semibold">{usd(res.cost_usd, 6)}</div>
                <div className="font-mono text-xs text-slate-500">{inr(res.cost_usd)}</div>
              </div>
              <div className="rounded-lg bg-slate-50 p-2">
                <div className="text-xs text-slate-500">latency</div>
                <div className="font-mono text-sm font-semibold">{ms(res.latency_ms)}</div>
              </div>
              <div className="rounded-lg bg-slate-50 p-2">
                <div className="text-xs text-slate-500">trace</div>
                <a className="font-mono text-xs text-blue-700 underline" href={`#/traces/${res.trace_id}`}>
                  {res.trace_id.slice(0, 8)}
                </a>
              </div>
            </div>
            <p className="text-xs text-slate-600">{res.reason}</p>
            {res.sources.length > 0 && (
              <details className="text-sm">
                <summary className="cursor-pointer font-medium">Sources ({res.sources.length})</summary>
                <ul className="mt-2 space-y-2">
                  {res.sources.map((s, i) => (
                    <li key={i} className="rounded-lg bg-slate-50 p-2 text-xs">
                      <div className="font-semibold">
                        {s.url ? <a className="text-blue-700 underline" href={s.url} target="_blank" rel="noreferrer">{s.title}</a> : s.title}
                        {s.score != null && <span className="ml-2 font-mono text-slate-500">{s.score}</span>}
                      </div>
                      <div className="mt-1 text-slate-600">{s.text}</div>
                    </li>
                  ))}
                </ul>
              </details>
            )}
          </div>
        )}
      </section>

      <section className="space-y-4">
        {res?.router_probs && (
          <div className="card">
            <h3 className="mb-2 text-sm font-semibold">Router: predicted success per route</h3>
            <RouterProbs probs={res.router_probs} tau={cfg?.tau ?? 0.7} chosen={res.route} />
            <p className="text-xs text-slate-500">Routes are listed cheapest first. The policy takes the first one at or above τ.</p>
          </div>
        )}
        <div className="card">
          <h3 className="mb-3 text-sm font-semibold">Route timeline</h3>
          {res ? <RouteTimeline steps={res.steps} /> : <p className="text-sm text-slate-500">Ask a question to see every step: the routing decision, tool calls, samples, the verifier and any escalation.</p>}
        </div>
      </section>
    </div>
  );
}
