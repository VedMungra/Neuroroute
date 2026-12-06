import { type ReactNode, useEffect, useRef, useState } from "react";
import { ApiError, api, inr, ms, usd } from "../api";
import RouteMap from "../components/RouteMap";
import RouteTimeline from "../components/RouteTimeline";
import { ConfidenceMeter, RouterProbs } from "../components/Widgets";
import {
  COMPLEXITY_HELP,
  COMPLEXITY_STYLE,
  IMAGE_TYPES,
  MAX_IMAGE_BYTES,
  modeHelp,
  modeLabel,
  profileHelp,
  profileLabel,
  routeName,
  routePhrase,
} from "../labels";
import type { Answer, AppConfig } from "../types";

const MAX_CHARS = 4000;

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

// The image example: a chart in web/public, read by the vision route.
const IMAGE_DEMO = {
  url: "/examples/revenue-chart.png",
  name: "revenue-chart.png",
  query: "Which quarter had the highest revenue, and how much was it?",
};

type Failure = { msg: string; status?: number };

const kb = (n: number) => (n >= 1024 * 1024 ? `${(n / 1024 / 1024).toFixed(1)} MB` : `${Math.max(1, Math.round(n / 1024))} KB`);

/** One or two plain sentences on what happened, for people who don't read the timeline. */
export function summarize(res: Answer): string {
  if (res.cached) return "Served from the cache: this question was answered recently, so it cost nothing this time.";
  if (res.route === "vision")
    return res.low_confidence
      ? "An image was attached, so Claude Haiku, which can read images, answered. The answer did not pass the free check, so treat it with care."
      : "An image was attached, so NeuroRoute sent it to Claude Haiku, which can read images. The learned router scores text questions only.";
  const by = routePhrase(res.final_route);
  const out: string[] = [];
  if (res.mode === "auto") {
    out.push(
      res.escalations > 0
        ? `NeuroRoute started with ${routePhrase(res.route)}, was not confident enough, and escalated ${
            res.escalations === 1 ? "once" : `${res.escalations} times`
          }; the answer came from ${by}.`
        : `Answered by ${by}.`,
    );
    if (res.low_confidence) out.push("Confidence stayed below the bar even after checking, so treat this answer with care.");
    else if (res.complexity === "high-risk") out.push("The router was unsure, so the answer was double-checked before it was returned.");
    else if (res.escalations === 0) out.push("The router was confident, so one answer and a free check were enough.");
  } else if (res.mode === "fixed") {
    out.push(`Baseline mode: answered by ${by}, with no routing and no checks.`);
  } else {
    out.push(`Forced route: answered by ${by}, with no checks.`);
  }
  if (res.fallback) out.push("A provider was unavailable, so a backup model answered.");
  return out.join(" ");
}

/** The model/tool graph for this request: the chosen route, then the rungs it escalates to.
 * The rung that produced the answer is highlighted; later rungs run only if needed. */
function PlannedPath({ plan, final }: { plan: string[]; final: string | null }) {
  return (
    <div className="text-xs text-slate-600" data-testid="planned-path">
      <span className="font-medium text-slate-500">Planned path: </span>
      {plan.map((p, i) => (
        <span key={p}>
          {i > 0 && <span className="text-slate-400"> → </span>}
          <span title={routeName(p)} className={p === final ? "rounded bg-blue-50 px-1 font-semibold text-blue-800" : ""}>
            {p}
          </span>
        </span>
      ))}
      {plan.length > 1 && <span className="text-slate-400"> · later steps run only if the check fails</span>}
    </div>
  );
}

function Fact({ label, value, sub }: { label: string; value: ReactNode; sub?: ReactNode }) {
  return (
    <div className="rounded-lg bg-slate-50 p-2.5">
      <div className="text-[11px] font-medium uppercase tracking-wide text-slate-500">{label}</div>
      <div className="mt-0.5 text-sm font-semibold">{value}</div>
      {sub && <div className="font-mono text-[11px] text-slate-500">{sub}</div>}
    </div>
  );
}

/** The same question served both ways: what the cheaper host saves and what it costs in time. */
function ProfileCompare({ fast, economy }: { fast: Answer; economy: Answer }) {
  const rows: [string, Answer][] = [
    ["fast", fast],
    ["economy", economy],
  ];
  const fair = !fast.cached && !economy.cached && fast.cost_usd > 0 && economy.cost_usd > 0;
  const saved = fair ? 1 - economy.cost_usd / fast.cost_usd : null;
  const slower = fair && fast.latency_ms > 0 ? economy.latency_ms / fast.latency_ms : null;
  return (
    <div className="card space-y-2" aria-label="Fast and economy compared">
      <h3 className="text-sm font-semibold">Same question, both serving profiles</h3>
      <table className="w-full text-sm">
        <thead>
          <tr className="text-left text-xs text-slate-500">
            <th className="py-1 font-medium">Serving</th>
            <th className="py-1 font-medium">Answer</th>
            <th className="py-1 font-medium">Answered by</th>
            <th className="py-1 text-right font-medium">Cost</th>
            <th className="py-1 text-right font-medium">Time</th>
          </tr>
        </thead>
        <tbody>
          {rows.map(([p, a]) => (
            <tr key={p} className="border-t border-slate-100">
              <td className="py-1">{profileLabel(p)}</td>
              <td className="py-1 break-words">{a.answer || "–"}</td>
              <td className="py-1">{routeName(a.final_route)}</td>
              <td className="py-1 text-right font-mono">{a.cached ? "cache hit" : usd(a.cost_usd, 6)}</td>
              <td className="py-1 text-right font-mono">{ms(a.latency_ms)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="text-xs text-slate-500">
        {saved != null && slower != null
          ? `Economy cost ${Math.round(100 * Math.abs(saved))}% ${saved >= 0 ? "less" : "more"} and took ${slower.toFixed(1)}× as long. ` +
            "Routing, tools and checks are the same; only the host serving the small and large models differs."
          : "One of these came from the cache, so its cost and time are not comparable. Ask a new question to compare."}
      </p>
    </div>
  );
}

function AnswerCard({ res, accept, image }: { res: Answer; accept: number; image: string | null }) {
  const checked = res.confidence != null;
  return (
    <div className="card space-y-4" data-testid="answer">
      {image && (
        <figure className="flex items-center gap-3 text-xs text-slate-500">
          <img src={image} alt="The image you sent" className="h-16 w-auto max-w-[8rem] rounded-md border border-slate-200 object-contain" />
          <figcaption>The image you sent</figcaption>
        </figure>
      )}
      {res.transcript && (
        <div className="text-xs text-slate-500">
          Heard: <span className="italic">“{res.transcript}”</span>
        </div>
      )}
      <div>
        <div className="text-xs font-medium uppercase tracking-wide text-slate-500">Answer</div>
        <div className="mt-1 break-words text-xl font-semibold">{res.answer || <span className="text-slate-400">no answer</span>}</div>
        <p className="mt-2 text-sm text-slate-600">{summarize(res)}</p>
      </div>

      <div className="grid grid-cols-2 gap-2 sm:grid-cols-3">
        <div className="col-span-2 sm:col-span-1">
          <Fact label="Answered by" value={routeName(res.final_route)} sub={res.final_route ?? undefined} />
        </div>
        <Fact label="Cost" value={<span className="font-mono">{usd(res.cost_usd, 6)}</span>} sub={inr(res.cost_usd)} />
        <Fact label="Time" value={<span className="font-mono">{ms(res.latency_ms)}</span>} />
      </div>

      <div className="flex flex-wrap gap-1.5">
        {res.complexity && (
          <span className={`chip ${COMPLEXITY_STYLE[res.complexity] ?? "bg-slate-100"}`} title={COMPLEXITY_HELP[res.complexity]}>
            complexity: {res.complexity}
          </span>
        )}
        {res.escalations > 0 && (
          <span className="chip bg-amber-100 text-amber-900" title="Moved up to a stronger model because confidence was low">
            {res.escalations} escalation{res.escalations > 1 ? "s" : ""}
          </span>
        )}
        {res.low_confidence && (
          <span className="chip bg-rose-100 text-rose-800" title="No attempt reached the confidence bar">
            low confidence
          </span>
        )}
        {res.fallback && (
          <span className="chip bg-rose-100 text-rose-800" title="A provider failed and a backup model answered">
            provider fallback
          </span>
        )}
        {res.profile && res.profile !== "fast" && (
          <span className="chip bg-teal-100 text-teal-900" title={profileHelp(res.profile)}>
            {profileLabel(res.profile)}
          </span>
        )}
        {res.cached && <span className="chip bg-lime-100 text-lime-900">cache hit</span>}
        {!res.used_large && !res.cached && <span className="chip bg-emerald-100 text-emerald-800">no large model</span>}
      </div>

      {res.plan && res.plan.length > 0 && <PlannedPath plan={res.plan} final={res.final_route} />}
      {checked ? (
        <ConfidenceMeter value={res.confidence} accept={accept} />
      ) : (
        <p className="text-xs text-slate-500">
          {res.route === "vision"
            ? `Confidence: not scored. One model reads the image, so there is no second opinion; the free answer check ${
                res.low_confidence ? "failed" : "passed"
              }.`
            : "Confidence: not checked (fixed and forced modes give one answer)."}
        </p>
      )}

      {res.sources.length > 0 && (
        <details className="text-sm">
          <summary className="cursor-pointer font-medium">
            Sources ({res.sources.length}) <span className="font-normal text-slate-500">· what the answer was based on</span>
          </summary>
          <ul className="mt-2 space-y-2">
            {res.sources.map((s, i) => (
              <li key={i} className="rounded-lg bg-slate-50 p-2 text-xs">
                <div className="font-semibold">
                  {s.url ? (
                    <a className="text-blue-700 underline" href={s.url} target="_blank" rel="noreferrer">
                      {s.title}
                    </a>
                  ) : (
                    s.title
                  )}
                  {s.score != null && <span className="ml-2 font-mono text-slate-500">{s.score}</span>}
                </div>
                <div className="mt-1 text-slate-600">{s.text}</div>
              </li>
            ))}
          </ul>
        </details>
      )}

      <details className="text-xs text-slate-600">
        <summary className="cursor-pointer font-medium text-slate-700">Technical details</summary>
        <dl className="mt-2 grid grid-cols-[auto_1fr] gap-x-3 gap-y-1">
          <dt className="text-slate-500">Reason</dt>
          <dd>{res.reason}</dd>
          <dt className="text-slate-500">Mode</dt>
          <dd className="font-mono">{res.mode}</dd>
          <dt className="text-slate-500">Serving</dt>
          <dd>{profileLabel(res.profile ?? "fast")}</dd>
          <dt className="text-slate-500">Route</dt>
          <dd className="font-mono">
            {res.route ?? "–"}
            {res.final_route !== res.route && ` → ${res.final_route}`}
          </dd>
          <dt className="text-slate-500">Trace</dt>
          <dd>
            <a className="font-mono text-blue-700 underline" href={`#/traces/${res.trace_id}`}>
              {res.trace_id.slice(0, 8)}
            </a>
          </dd>
        </dl>
      </details>
    </div>
  );
}

function ErrorBox({ err }: { err: Failure }) {
  const hint =
    err.status === 429
      ? "The demo's spending or rate limit was reached. Questions asked before still work from the cache; new ones work again later."
      : err.status === 503
        ? "A model provider is not responding. Try again in a minute."
        : err.status === 413 || err.status === 415
          ? "Record again in the browser, or send a smaller audio file."
          : null;
  return (
    <div className="card border-rose-200 bg-rose-50 text-sm text-rose-800" role="alert">
      <div className="font-semibold">Couldn't get an answer</div>
      <div className="mt-1">{err.msg}</div>
      {hint && <div className="mt-1 text-rose-700">{hint}</div>}
    </div>
  );
}

/** The proof first: what NeuroRoute measured against the fixed pipeline. */
const HERO_STATS: [string, string][] = [
  ["+9.5 pts", "accuracy vs the fixed pipeline (p = 0.006)"],
  ["−36%", "model cost vs the fixed pipeline"],
  ["−82%", "more on Economy serving, same accuracy"],
  ["6 routes", "3 models, verifier, escalation"],
];

/** The right-hand column shows one panel at a time, switched with buttons. */
type Panel = "map" | "estimate" | "steps" | "how";
const PANELS: { id: Panel; label: string; needsAnswer: boolean }[] = [
  { id: "map", label: "Route map", needsAnswer: false },
  { id: "estimate", label: "Router estimate", needsAnswer: true },
  { id: "steps", label: "Steps", needsAnswer: true },
  { id: "how", label: "How it works", needsAnswer: false },
];

function Hero() {
  return (
    <section className="card flex flex-col gap-4 lg:flex-row lg:items-center lg:justify-between">
      <div>
        <h1 className="text-xl font-semibold tracking-tight">The cheapest path that is still likely to be right</h1>
        <p className="mt-1 text-sm text-slate-600">
          Each question gets its own path through models and tools, is checked, and escalates only when needed.
        </p>
      </div>
      <dl className="grid grid-cols-2 gap-x-6 gap-y-2 sm:grid-cols-4 lg:shrink-0">
        {HERO_STATS.map(([value, label]) => (
          <div key={value} title={label}>
            <dt className="sr-only">{label}</dt>
            <dd className="text-lg font-semibold text-slate-950">{value}</dd>
            <dd className="max-w-[11rem] text-xs leading-snug text-slate-500">{label}</dd>
          </div>
        ))}
      </dl>
    </section>
  );
}

function Thinking() {
  return (
    <div className="card flex items-center gap-3 text-sm text-slate-600" role="status">
      <span className="h-4 w-4 animate-spin rounded-full border-2 border-blue-500 border-t-transparent" />
      <div>
        <div className="font-medium text-slate-800">Choosing a route and answering…</div>
        <div className="text-xs">Usually under 2 seconds; questions that get double-checked take longer.</div>
      </div>
    </div>
  );
}

function HowItWorks({ cfg }: { cfg: AppConfig | null }) {
  const tau = cfg?.tau ?? 0.8;
  const steps: [string, string][] = [
    ["Estimate", "The router predicts how likely each route is to answer your question correctly."],
    [
      "Choose",
      `It takes the cheapest route at or above the bar (τ = ${tau}): the small model alone, or with documents, web search or a calculator, or the large model.`,
    ],
    ["Check", "The answer is checked. When the router was unsure, it gets extra samples and a second opinion from another model."],
    ["Escalate or stop", "If confidence is still too low, a stronger model tries, within $0.01 and 20 seconds per question."],
  ];
  return (
    <div className="card space-y-4" data-testid="how-it-works">
      <h3 className="text-sm font-semibold">How NeuroRoute answers</h3>
      <ol className="space-y-3">
        {steps.map(([title, text], i) => (
          <li key={title} className="flex gap-3 text-sm">
            <span className="grid h-6 w-6 shrink-0 place-items-center rounded-full bg-blue-600 text-xs font-bold text-white">{i + 1}</span>
            <div>
              <div className="font-medium">{title}</div>
              <div className="text-slate-600">{text}</div>
            </div>
          </li>
        ))}
      </ol>
      <p className="border-t border-slate-100 pt-3 text-xs text-slate-500">
        After you ask, this side shows the router's estimate for every route and each step it took, with its model, tokens,
        cost and time.
      </p>
    </div>
  );
}

export default function Playground() {
  const [cfg, setCfg] = useState<AppConfig | null>(null);
  const [query, setQuery] = useState("");
  const [mode, setMode] = useState("auto");
  const [profile, setProfile] = useState("fast");
  const [panel, setPanel] = useState<Panel>("how");
  // The latest answer per serving profile for the current question, to compare them.
  const [byProfile, setByProfile] = useState<Record<string, Answer>>({});
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<Failure | null>(null);
  const [res, setRes] = useState<Answer | null>(null);
  const [recording, setRecording] = useState(false);
  const [recSecs, setRecSecs] = useState(0);
  const rec = useRef<MediaRecorder | null>(null);
  const chunks = useRef<Blob[]>([]);
  const box = useRef<HTMLTextAreaElement | null>(null);
  const picker = useRef<HTMLInputElement | null>(null);
  const [image, setImage] = useState<File | null>(null);
  const [preview, setPreview] = useState<string | null>(null);
  const [sentImage, setSentImage] = useState<string | null>(null);
  const [dragging, setDragging] = useState(false);

  useEffect(() => {
    api.config().then(setCfg).catch(() => setCfg(null));
  }, []);

  useEffect(() => {
    if (!recording) return;
    setRecSecs(0);
    const t = setInterval(() => setRecSecs((s) => s + 1), 1000);
    return () => clearInterval(t);
  }, [recording]);

  useEffect(() => {
    if (!image) {
      setPreview(null);
      return;
    }
    const url = URL.createObjectURL(image);
    setPreview(url);
    return () => URL.revokeObjectURL(url);
  }, [image]);

  function attach(f: File | null | undefined) {
    if (!f) return;
    if (!IMAGE_TYPES.includes(f.type)) {
      setErr({ msg: "That file is not a supported image. Use PNG, JPEG, WebP or GIF." });
      return;
    }
    if (f.size > MAX_IMAGE_BYTES) {
      setErr({ msg: `The image is ${kb(f.size)}; the limit is 5 MB.` });
      return;
    }
    setErr(null);
    setImage(f);
  }

  async function loadImageDemo() {
    try {
      const blob = await (await fetch(IMAGE_DEMO.url)).blob();
      attach(new File([blob], IMAGE_DEMO.name, { type: blob.type || "image/png" }));
      setQuery(IMAGE_DEMO.query);
      box.current?.focus();
    } catch (e) {
      setErr({ msg: `Couldn't load the example image: ${(e as Error).message}` });
    }
  }

  async function run(fn: () => Promise<Answer>) {
    setBusy(true);
    setPanel("map");
    setErr(null);
    try {
      const a = await fn();
      setRes(a);
      setByProfile((prev) => {
        const same = Object.values(prev).every((p) => p.query === a.query && p.mode === a.mode);
        return { ...(same ? prev : {}), [a.profile ?? "fast"]: a };
      });
    } catch (e) {
      setErr({ msg: (e as Error).message, status: e instanceof ApiError ? e.status : undefined });
    } finally {
      setBusy(false);
    }
  }

  // The answer card keeps its own copy of the sent image; free the previous one.
  const showSent = (url: string | null) =>
    setSentImage((old) => {
      if (old) URL.revokeObjectURL(old);
      return url;
    });

  const tooLong = query.length > MAX_CHARS;
  const canAsk = !busy && !tooLong && (!!query.trim() || !!image);
  const ask = () => {
    if (!canAsk) return;
    if (image) {
      const sent = image;
      showSent(URL.createObjectURL(sent));
      run(() => api.answerImage(sent, query, "auto"));
    } else {
      showSent(null);
      run(() => api.answer(query, mode, profile));
    }
  };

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
        run(() => api.answerAudio(blob, mode, undefined, profile));
      };
      rec.current = r;
      r.start();
      setRecording(true);
    } catch (e) {
      setErr({ msg: `Microphone not available: ${(e as Error).message}` });
    }
  }

  const accept = cfg?.accept ?? 0.75;
  const modes = cfg?.modes ?? ["auto", "fixed"];
  const forced = modes.filter((m) => m !== "auto" && m !== "fixed");
  const profiles = cfg?.profiles ?? ["fast"];
  return (
    <div className="space-y-6">
      <Hero />
      <div className="grid gap-6 grid-cols-1 lg:grid-cols-[minmax(0,1fr)_minmax(0,1.1fr)]">
        <section className="space-y-4">
          <div>
            <h2 className="text-lg font-semibold">Ask a question</h2>
            <p className="text-sm text-slate-600">
              NeuroRoute picks the cheapest model and tools likely to get it right, checks the answer, and calls a stronger
              model only when it has to.
            </p>
          </div>
          <div
            className={`card space-y-3 ${dragging ? "border-blue-400 ring-2 ring-blue-100" : ""}`}
            onDragOver={(e) => {
              if (Array.from(e.dataTransfer.items).some((i) => i.kind === "file")) {
                e.preventDefault();
                setDragging(true);
              }
            }}
            onDragLeave={() => setDragging(false)}
            onDrop={(e) => {
              e.preventDefault();
              setDragging(false);
              attach(e.dataTransfer.files[0]);
            }}
          >
            <div>
              <textarea
                ref={box}
                aria-label="Your question"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) ask();
                }}
                onPaste={(e) => {
                  const f = Array.from(e.clipboardData?.files ?? []).find((x) => x.type.startsWith("image/"));
                  if (f) {
                    e.preventDefault();
                    attach(f);
                  }
                }}
                rows={4}
                placeholder={
                  image ? "Ask about the image (optional)…" : "Type a question, press Record, or add an image…"
                }
                className={`field w-full resize-y p-3 text-sm outline-none focus:ring-2 ${
                  tooLong ? "border-rose-400 focus:ring-rose-100" : "focus:border-blue-500 focus:ring-blue-500/20"
                }`}
              />
              <div className="mt-1 flex justify-between text-xs text-slate-500">
                <span>
                  <kbd className="rounded border border-slate-300 bg-slate-50 px-1">Ctrl</kbd> +{" "}
                  <kbd className="rounded border border-slate-300 bg-slate-50 px-1">Enter</kbd> to ask
                </span>
                {query.length > MAX_CHARS - 500 && (
                  <span className={tooLong ? "font-medium text-rose-700" : ""}>
                    {query.length.toLocaleString("en-US")} / {MAX_CHARS.toLocaleString("en-US")}
                  </span>
                )}
              </div>
            </div>
            {image && preview && (
              <div className="flex items-center gap-3 rounded-lg border border-violet-200 bg-violet-50 p-2" data-testid="attached-image">
                <img src={preview} alt="Attached image" className="h-12 w-12 rounded object-cover" />
                <div className="min-w-0 flex-1 text-xs">
                  <div className="truncate font-medium text-slate-800">{image.name || "pasted image"}</div>
                  <div className="text-slate-500">{kb(image.size)} · read by the vision route</div>
                </div>
                <button className="btn px-2 py-1 text-xs text-slate-600 hover:bg-violet-100" onClick={() => setImage(null)}>
                  Remove
                </button>
              </div>
            )}
            <input
              ref={picker}
              type="file"
              accept={IMAGE_TYPES.join(",")}
              className="hidden"
              aria-label="Choose an image"
              onChange={(e) => {
                attach(e.target.files?.[0]);
                e.target.value = "";
              }}
            />
            <div className="flex flex-wrap items-center gap-2">
              <select
                aria-label="Mode"
                disabled={!!image}
                value={image ? "auto" : mode}
                onChange={(e) => setMode(e.target.value)}
                className="field w-full px-2 py-2 text-sm sm:w-auto"
              >
                {modes.includes("auto") && <option value="auto">{modeLabel("auto")}</option>}
                {modes.includes("fixed") && <option value="fixed">{modeLabel("fixed")}</option>}
                {forced.length > 0 && (
                  <optgroup label="Force one route (no checks)">
                    {forced.map((m) => (
                      <option key={m} value={m}>
                        {modeLabel(m)}
                      </option>
                    ))}
                  </optgroup>
                )}
              </select>
              <button className="btn btn-primary" disabled={!canAsk} onClick={ask}>
                {busy ? "Answering…" : "Ask"}
              </button>
              <button
                className={`btn border ${recording ? "border-rose-300 bg-rose-50 text-rose-700" : "border-white/12 bg-white/[0.04] hover:bg-white/[0.08]"}`}
                disabled={(busy && !recording) || !!image}
                title={image ? "Remove the image to record a question" : undefined}
                onClick={toggleRecord}
                aria-pressed={recording}
              >
                <span className={`h-2.5 w-2.5 rounded-full ${recording ? "animate-pulse bg-rose-600" : "bg-slate-400"}`} />
                {recording ? `Stop · 0:${String(recSecs).padStart(2, "0")}` : "Record"}
              </button>
              <button
                className="btn btn-ghost"
                disabled={busy || recording}
                onClick={() => picker.current?.click()}
              >
                {image ? "Change image" : "Add image"}
              </button>
            </div>
            <p className="text-xs text-slate-500">
              {image
                ? "An image is attached, so NeuroRoute uses the vision route: Claude Haiku reads it. Remove the image to choose a mode."
                : `${modeHelp(mode)} You can also paste or drop an image.`}
            </p>
            {profiles.length > 1 && (
              <div className="flex flex-wrap items-center gap-1.5" role="group" aria-label="Serving profile">
                <span className="text-xs text-slate-500">Serving:</span>
                {profiles.map((p) => (
                  <button
                    key={p}
                    type="button"
                    aria-pressed={profile === p}
                    disabled={!!image}
                    title={profileHelp(p)}
                    className={`chip ${profile === p ? "bg-blue-600 text-white" : "bg-slate-100 text-slate-700 hover:bg-slate-200"}`}
                    onClick={() => setProfile(p)}
                  >
                    {profileLabel(p)}
                  </button>
                ))}
                <span className="text-xs text-slate-500">
                  {image ? "Images are always read by the vision model." : profileHelp(profile)}
                </span>
              </div>
            )}
            <div className="flex flex-wrap items-center gap-1.5">
              <span className="text-xs text-slate-500">Try an example:</span>
              {DEMOS.map((d) => (
                <button
                  key={d.label}
                  title={d.query}
                  className="chip bg-slate-100 text-slate-700 hover:bg-slate-200"
                  onClick={() => {
                    setQuery(d.query);
                    box.current?.focus();
                  }}
                >
                  {d.label}
                </button>
              ))}
              <button title={IMAGE_DEMO.query} className="chip bg-violet-100 text-violet-800 hover:bg-violet-200" onClick={loadImageDemo}>
                Image
              </button>
            </div>
          </div>

          <div aria-live="polite" className="space-y-4">
            {busy && <Thinking />}
            {err && !busy && <ErrorBox err={err} />}
            {res && !busy && <AnswerCard res={res} accept={accept} image={res.route === "vision" ? sentImage : null} />}
            {!busy && byProfile.fast && byProfile.economy && (
              <ProfileCompare fast={byProfile.fast} economy={byProfile.economy} />
            )}
          </div>
        </section>

        <section className="space-y-4">
          <div className="flex flex-wrap gap-1 rounded-lg border border-slate-200 bg-slate-50 p-1" role="group" aria-label="Panels">
            {PANELS.map((p) => (
              <button
                key={p.id}
                type="button"
                className="seg disabled:cursor-not-allowed disabled:opacity-40"
                aria-pressed={panel === p.id}
                disabled={p.needsAnswer && !res}
                title={p.needsAnswer && !res ? "Ask a question first" : undefined}
                onClick={() => setPanel(p.id)}
              >
                {p.label}
              </button>
            ))}
          </div>
          {panel === "map" && <RouteMap res={res} busy={busy} profile={profile} />}
          {panel === "how" && <HowItWorks cfg={cfg} />}
          {panel === "estimate" && res?.router_probs && (
            <div className="card">
              <h3 className="text-sm font-semibold">Router estimate: chance each route gets it right</h3>
              <p className="mb-2 text-xs text-slate-500">
                Cheapest first. NeuroRoute takes the first route at or above the dashed line; the chosen one is blue.
              </p>
              <RouterProbs probs={res.router_probs} tau={cfg?.tau ?? 0.8} chosen={res.route} />
            </div>
          )}
          {panel === "estimate" && res && !res.router_probs && (
            <p className="card text-sm text-slate-600">No router estimate: this answer did not go through the router (forced route, image or cache).</p>
          )}
          {panel === "steps" && res && (
            <div className="card">
              <h3 className="mb-3 text-sm font-semibold">Every step it took</h3>
              <RouteTimeline steps={res.steps} />
            </div>
          )}
          {cfg && (
            <p className="text-xs text-slate-500">
              Router: <b>{cfg.router}</b> · bar τ = {cfg.tau} · confidence {cfg.calibrated ? "calibrated" : "not calibrated"} · accept
              at {Math.round(100 * accept)}%
            </p>
          )}
        </section>
      </div>
    </div>
  );
}
