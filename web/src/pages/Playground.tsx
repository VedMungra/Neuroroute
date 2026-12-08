import { type ReactNode, useEffect, useRef, useState } from "react";
import { ApiError, api, inr, ms, usd } from "../api";
import RouteMap from "../components/RouteMap";
import { ConfidenceMeter, RouterProbs } from "../components/Widgets";
import {
  COMPLEXITY_HELP,
  COMPLEXITY_STYLE,
  IMAGE_TYPES,
  MAX_IMAGE_BYTES,
  levelHelp,
  levelLabel,
  modeHelp,
  modeLabel,
  profileHelp,
  profileLabel,
  routeName,
  routePhrase,
  routeShort,
} from "../labels";
import type { Answer, AppConfig, FeedbackResult, SimilarQuestion } from "../types";

const MAX_CHARS = 4000;

type Failure = { msg: string; status?: number };

// The browser's speech recognition (Chrome and Edge), typed loosely: not in TypeScript's DOM lib.
type SpeechResultEvent = { results: ArrayLike<ArrayLike<{ transcript: string }>> };
interface SpeechRecognitionLike {
  lang: string;
  continuous: boolean;
  interimResults: boolean;
  onresult: ((e: SpeechResultEvent) => void) | null;
  onerror: ((e: { error: string }) => void) | null;
  onend: (() => void) | null;
  start(): void;
  stop(): void;
  abort(): void;
}
type SpeechRecognitionCtor = new () => SpeechRecognitionLike;

const MAX_PDF_BYTES = 10 * 1024 * 1024;
const kb = (n: number) => (n >= 1024 * 1024 ? `${(n / 1024 / 1024).toFixed(1)} MB` : `${Math.max(1, Math.round(n / 1024))} KB`);

/** One or two plain sentences on what happened, for people who don't read the timeline. */
export function summarize(res: Answer): string {
  if (res.cached) return "From the cache: no cost.";
  if (res.route === "vision")
    return res.low_confidence
      ? "Read by Claude Haiku (vision). It failed the answer check: treat this answer with care."
      : "Read by Claude Haiku (vision).";
  const by = routePhrase(res.final_route);
  const out: string[] = [];
  if (res.mode === "auto") {
    out.push(
      res.escalations > 0
        ? `Started with ${routePhrase(res.route)}, escalated ${
            res.escalations === 1 ? "once" : `${res.escalations} times`
          }; answered by ${by}.`
        : `Answered by ${by}.`,
    );
    if (res.low_confidence) out.push("Still below the confidence bar: treat this answer with care.");
    else if (res.complexity === "high-risk") out.push("The router was unsure, so it was double-checked.");
    else if (res.escalations === 0) out.push("The router was confident: one answer, free check.");
  } else if (res.mode === "fixed") {
    out.push(`Baseline: ${by}, no routing or checks.`);
  } else {
    out.push(`Forced route: ${by}, no checks.`);
  }
  if (res.fallback) out.push("A provider was down, so a backup model answered.");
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

const ROUTE_IDS = ["small", "small_math", "small_rag", "small_web", "large", "large_rag"];

/** "Why this route": the practice questions closest to this one, and which routes answered
 * each correctly when every route was tried on it. The router learned from these results. */
export function WhyThisRoute({ similar, chosen }: { similar: SimilarQuestion[]; chosen: string | null }) {
  const hits = chosen ? similar.filter((s) => s.right.includes(chosen)).length : 0;
  return (
    <details open className="rounded-lg border border-slate-200 bg-[#0e0f11] p-3 text-sm" data-testid="why-this-route">
      <summary className="cursor-pointer font-medium">
        Why this route?{" "}
        <span className="font-normal text-slate-500">· the closest questions it learned from</span>
      </summary>
      <p className="mt-2 text-xs text-slate-600">
        The router learned from 1,150 practice questions, each answered by every route. These are the closest to yours
        {chosen && (
          <>
            ; <b>{routeName(chosen)}</b> got {hits} of {similar.length} right
          </>
        )}
        .
      </p>
      <ul className="mt-2 space-y-2">
        {similar.map((s) => (
          <li key={s.question} className="rounded-md border border-slate-200 bg-slate-100 p-2.5 text-xs" data-testid="similar-question">
            <div className="flex items-start justify-between gap-2">
              <span className="text-sm text-slate-900">“{s.question}”</span>
              <span className="shrink-0 font-mono text-slate-500" title="Similarity of meaning (1 = same)">
                {s.similarity.toFixed(2)}
              </span>
            </div>
            <div className="mt-2 flex flex-wrap gap-1">
              {ROUTE_IDS.map((r) => {
                const ok = s.right.includes(r);
                return (
                  <span
                    key={r}
                    title={`${routeName(r)}: ${ok ? "right" : "wrong"} on this question`}
                    className={`chip ${ok ? "bg-emerald-200 text-emerald-900" : "border border-slate-300 text-slate-500"} ${
                      r === chosen ? "ring-2 ring-blue-500" : ""
                    }`}
                  >
                    {ok ? "✓" : "✗"} {routeShort(r)}
                  </span>
                );
              })}
            </div>
          </li>
        ))}
      </ul>
    </details>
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
          ? `Economy cost ${Math.round(100 * Math.abs(saved))}% ${saved >= 0 ? "less" : "more"} and took ${slower.toFixed(1)}× as long.`
          : "One came from the cache, so they can't be compared."}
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
      {res.risk && <RiskNote risk={res.risk} />}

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
        {res.mode === "auto" && res.accuracy && res.accuracy !== "balanced" && (
          <span className="chip bg-indigo-100 text-indigo-900" title={levelHelp(res.accuracy)}>
            accuracy: {levelLabel(res.accuracy)}
          </span>
        )}
        {res.cached && <span className="chip bg-lime-100 text-lime-900">cache hit</span>}
        {!res.used_large && !res.cached && <span className="chip bg-emerald-100 text-emerald-800">no large model</span>}
      </div>

      {res.plan && res.plan.length > 0 && <PlannedPath plan={res.plan} final={res.final_route} />}
      {res.similar && res.similar.length > 0 && <WhyThisRoute similar={res.similar} chosen={res.route} />}
      {checked ? (
        <ConfidenceMeter value={res.confidence} accept={accept} />
      ) : (
        <p className="text-xs text-slate-500">
          {res.route === "vision"
            ? `Confidence: not scored (one vision model); answer check ${res.low_confidence ? "failed" : "passed"}.`
            : "Confidence: not checked in this mode."}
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

      <FeedbackBar key={res.trace_id} traceId={res.trace_id} />

      <details className="text-xs text-slate-600">
        <summary className="cursor-pointer font-medium text-slate-700">Technical details</summary>
        <dl className="mt-2 grid grid-cols-[auto_1fr] gap-x-3 gap-y-1">
          <dt className="text-slate-500">Reason</dt>
          <dd>{res.reason}</dd>
          <dt className="text-slate-500">Mode</dt>
          <dd className="font-mono">{res.mode}</dd>
          <dt className="text-slate-500">Serving</dt>
          <dd>{profileLabel(res.profile ?? "fast")}</dd>
          {res.mode === "auto" && res.accuracy && (
            <>
              <dt className="text-slate-500">Accuracy</dt>
              <dd>{levelLabel(res.accuracy)}</dd>
            </>
          )}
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

/** High-stakes requests (personal health, legal, money or security advice, self-harm): the
 * answer was checked more strictly, and it is general information, not professional advice. */
function RiskNote({ risk }: { risk: string }) {
  if (risk === "self_harm")
    return (
      <div className="rounded-lg border border-rose-300 bg-rose-50 p-3 text-sm text-rose-900" role="note" data-testid="risk-note">
        If you are thinking about suicide or hurting yourself, please talk to someone now. In India, call Tele-MANAS on{" "}
        <b>14416</b> (free, 24/7) or emergency <b>112</b>; elsewhere, find a local helpline at{" "}
        <a className="underline" href="https://findahelpline.com" target="_blank" rel="noreferrer">
          findahelpline.com
        </a>
        .
      </div>
    );
  return (
    <div className="rounded-lg border border-amber-300 bg-amber-50 p-3 text-sm text-amber-900" role="note" data-testid="risk-note">
      High-stakes question ({risk}): answered by the large model and checked more strictly. This is general information,
      not professional advice; for decisions about your health, legal situation, money or accounts, ask a qualified
      professional.
    </div>
  );
}

/** Right / Wrong: a wrong answer leaves the cache at once; a verdict on a routed answer also
 * becomes a training label for the router. */
function FeedbackBar({ traceId }: { traceId: string }) {
  const [done, setDone] = useState<FeedbackResult | null>(null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const send = async (correct: boolean) => {
    setBusy(true);
    setErr(null);
    try {
      setDone(await api.feedback(traceId, correct));
    } catch (e) {
      setErr((e as Error).message);
    } finally {
      setBusy(false);
    }
  };
  const note = done
    ? done.correct
      ? "Thanks: marked right."
      : done.evicted
        ? "Marked wrong: removed from the cache, so the next ask is answered afresh."
        : "Marked wrong."
    : null;
  return (
    <div className="flex flex-wrap items-center gap-2 text-sm" data-testid="feedback">
      <span className="text-slate-600">Was this right?</span>
      <button
        type="button"
        className={`rounded-lg border px-3 py-1 font-medium transition disabled:opacity-60 ${
          done?.correct === true
            ? "border-emerald-500 bg-emerald-600 text-white"
            : "border-slate-300 text-slate-800 hover:bg-slate-100"
        }`}
        disabled={busy}
        aria-pressed={done?.correct === true}
        onClick={() => send(true)}
      >
        {done?.correct === true ? "✓ Right" : "Right"}
      </button>
      <button
        type="button"
        className={`rounded-lg border px-3 py-1 font-medium transition disabled:opacity-60 ${
          done?.correct === false
            ? "border-rose-500 bg-rose-600 text-white"
            : "border-slate-300 text-slate-800 hover:bg-slate-100"
        }`}
        disabled={busy}
        aria-pressed={done?.correct === false}
        onClick={() => send(false)}
      >
        {done?.correct === false ? "✗ Wrong" : "Wrong"}
      </button>
      {busy && <span className="text-xs text-slate-500">Saving…</span>}
      {note && (
        <span className={`text-xs ${done?.correct ? "text-emerald-800" : "text-rose-800"}`} role="status">
          {note}
          {done?.router_label ? " It also becomes a training label for the router." : ""}
        </span>
      )}
      {err && <span className="text-xs text-rose-700">{err}</span>}
    </div>
  );
}

function ErrorBox({ err }: { err: Failure }) {
  const hint =
    err.status === 429
      ? "Limit reached. Cached questions still work; try new ones later."
      : err.status === 503
        ? "A model provider isn't responding. Try again shortly."
        : err.status === 413 || err.status === 415
          ? "Record again, or send a smaller file."
          : null;
  return (
    <div className="card border-rose-200 bg-rose-50 text-sm text-rose-800" role="alert">
      <div className="font-semibold">Couldn't get an answer</div>
      <div className="mt-1">{err.msg}</div>
      {hint && <div className="mt-1 text-rose-700">{hint}</div>}
    </div>
  );
}

/** The proof first, from one test only so the figures compare: router v3 against the fixed
 * pipeline on 359 held-out questions, end to end (docs/live-router.json). Other tests have
 * their own labelled cards on the Benchmark page. */
const HERO_STATS: [string, string][] = [
  ["−38%", "model cost vs always using the large model"],
  ["89.7%", "accurate vs 86.1% for the large model (p = 0.015)"],
  ["−71%", "model cost on easy everyday questions, same 100% accuracy"],
];

/** The right-hand column shows one panel at a time, switched with buttons. */
type Panel = "map" | "estimate" | "how";
const PANELS: { id: Panel; label: string; needsAnswer: boolean }[] = [
  { id: "map", label: "Route map", needsAnswer: false },
  { id: "estimate", label: "Router estimate", needsAnswer: true },
  { id: "how", label: "How it works", needsAnswer: false },
];

function Hero() {
  return (
    <section className="card flex flex-col gap-4 lg:flex-row lg:items-center lg:justify-between">
      <div>
        <h1 className="text-xl font-semibold tracking-tight">The cheapest path that is still likely to be right</h1>
        <p className="mt-1 text-sm text-slate-500">Measured on 359 questions it never saw</p>
      </div>
      <dl className="grid grid-cols-2 gap-x-6 gap-y-2 sm:grid-cols-3 lg:shrink-0">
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
      </div>
    </div>
  );
}

function HowItWorks({ cfg }: { cfg: AppConfig | null }) {
  const tau = cfg?.tau ?? 0.8;
  const steps: [string, string][] = [
    ["Estimate", "Predicts each route's chance of being right."],
    ["Choose", `Takes the cheapest route at or above τ = ${tau}.`],
    ["Check", "Checks the answer; unsure ones get extra samples and a second opinion."],
    ["Escalate or stop", "Low confidence: a stronger model tries, within $0.01 and 20 s."],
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
    </div>
  );
}

export default function Playground() {
  const [cfg, setCfg] = useState<AppConfig | null>(null);
  const [query, setQuery] = useState("");
  const [mode, setMode] = useState("auto");
  const [profile, setProfile] = useState("fast");
  const [accuracy, setAccuracy] = useState("balanced");
  const [panel, setPanel] = useState<Panel>("how");
  // The latest answer per serving profile for the current question, to compare them.
  const [byProfile, setByProfile] = useState<Record<string, Answer>>({});
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<Failure | null>(null);
  const [res, setRes] = useState<Answer | null>(null);
  const [recording, setRecording] = useState(false);
  const [recSecs, setRecSecs] = useState(0);
  const rec = useRef<MediaRecorder | null>(null);
  const cancelled = useRef(false);
  const speech = useRef<SpeechRecognitionLike | null>(null);
  const before = useRef(""); // the box's text when the microphone started
  const [transcribing, setTranscribing] = useState(false);
  const chunks = useRef<Blob[]>([]);
  const box = useRef<HTMLTextAreaElement | null>(null);
  const picker = useRef<HTMLInputElement | null>(null);
  const [image, setImage] = useState<File | null>(null);
  const [pdf, setPdf] = useState<File | null>(null);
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
    if (f.type === "application/pdf" || f.name.toLowerCase().endsWith(".pdf")) {
      if (f.size > MAX_PDF_BYTES) {
        setErr({ msg: `The PDF is ${kb(f.size)}; the limit is 10 MB.` });
        return;
      }
      setErr(null);
      setImage(null);
      setPdf(f);
      return;
    }
    if (!IMAGE_TYPES.includes(f.type)) {
      setErr({ msg: "That file is not a supported image or PDF. Use PNG, JPEG, WebP, GIF or PDF." });
      return;
    }
    if (f.size > MAX_IMAGE_BYTES) {
      setErr({ msg: `The image is ${kb(f.size)}; the limit is 5 MB.` });
      return;
    }
    setErr(null);
    setPdf(null);
    setImage(f);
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

  // The accuracy level to send: only in auto mode, and only when it is not the default.
  const level = mode === "auto" && accuracy !== (cfg?.default_level ?? "balanced") ? accuracy : undefined;
  const tooLong = query.length > MAX_CHARS;
  const canAsk = !busy && !tooLong && (!!query.trim() || !!image || !!pdf);
  const ask = () => {
    if (!canAsk) return;
    if (pdf) {
      const sent = pdf;
      showSent(null);
      run(() => api.answerPdf(sent, query));
    } else if (image) {
      const sent = image;
      showSent(URL.createObjectURL(sent));
      run(() => api.answerImage(sent, query, "auto"));
    } else {
      showSent(null);
      run(() => api.answer(query, mode, profile, level));
    }
  };

  /** The microphone types the question into the box; nothing is asked until Ask is pressed.
   * Chrome and Edge type live (the browser's speech recognition); elsewhere the recording is
   * transcribed by Whisper when it stops. Cancel puts the box back as it was. */
  function cancelRecord() {
    cancelled.current = true;
    if (speech.current) speech.current.abort();
    else rec.current?.stop();
    setQuery(before.current);
  }

  const joinText = (base: string, said: string) => [base.trim(), said.trim()].filter(Boolean).join(" ");

  function startLiveTyping(Recognition: SpeechRecognitionCtor): void {
    const s = new Recognition();
    s.lang = "en-US";
    s.continuous = true;
    s.interimResults = true;
    s.onresult = (e: SpeechResultEvent) => {
      let said = "";
      for (let i = 0; i < e.results.length; i++) said += e.results[i][0].transcript;
      setQuery(joinText(before.current, said));
    };
    s.onerror = (e: { error: string }) => {
      if (e.error === "aborted") return;
      // Live typing unavailable here (no network to the speech service, or blocked): record
      // and transcribe on the server instead.
      speech.current = null;
      setRecording(false);
      if (e.error === "network" || e.error === "service-not-allowed") void startRecording();
      else if (e.error === "not-allowed") setErr({ msg: "Microphone not allowed: allow it in the browser to speak a question." });
      else if (e.error !== "no-speech") setErr({ msg: `Speech recognition failed: ${e.error}` });
    };
    s.onend = () => {
      if (speech.current === s) {
        speech.current = null;
        setRecording(false);
        box.current?.focus();
      }
    };
    speech.current = s;
    s.start();
    setRecording(true);
  }

  async function startRecording() {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const r = new MediaRecorder(stream);
      chunks.current = [];
      r.ondataavailable = (e) => chunks.current.push(e.data);
      r.onstop = async () => {
        stream.getTracks().forEach((t) => t.stop());
        setRecording(false);
        if (cancelled.current) return; // Cancel: throw the recording away
        const blob = new Blob(chunks.current, { type: r.mimeType || "audio/webm" });
        setTranscribing(true);
        try {
          const { text } = await api.transcribe(blob);
          setQuery(joinText(before.current, text));
          box.current?.focus();
        } catch (e) {
          setErr({ msg: (e as Error).message, status: e instanceof ApiError ? e.status : undefined });
        } finally {
          setTranscribing(false);
        }
      };
      rec.current = r;
      r.start();
      setRecording(true);
    } catch (e) {
      setErr({ msg: `Microphone not available: ${(e as Error).message}` });
    }
  }

  async function toggleRecord() {
    if (recording) {
      if (speech.current) speech.current.stop();
      else rec.current?.stop();
      return;
    }
    cancelled.current = false;
    before.current = query;
    setErr(null);
    const w = window as unknown as { SpeechRecognition?: SpeechRecognitionCtor; webkitSpeechRecognition?: SpeechRecognitionCtor };
    const Recognition = w.SpeechRecognition ?? w.webkitSpeechRecognition;
    if (Recognition) startLiveTyping(Recognition);
    else await startRecording();
  }

  const accept = cfg?.accept ?? 0.75;
  const modes = cfg?.modes ?? ["auto", "fixed"];
  const forced = modes.filter((m) => m !== "auto" && m !== "fixed");
  const profiles = cfg?.profiles ?? ["fast"];
  // The accuracy dial, cheapest bar first; it only applies to routed text questions.
  const levels = Object.entries(cfg?.levels ?? {})
    .sort(([, a], [, b]) => a - b)
    .map(([name]) => name);
  const dialOff = mode !== "auto" || !!image || !!pdf;
  return (
    <div className="space-y-6">
      <Hero />
      <div className="grid gap-6 grid-cols-1 lg:grid-cols-[minmax(0,1fr)_minmax(0,1.1fr)]">
        <section className="space-y-4">
          <div>
            <h2 className="text-lg font-semibold">Ask a question</h2>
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
                  image
                    ? "Ask about the image (optional)…"
                    : pdf
                      ? "Ask about the PDF (optional)…"
                      : "Type a question, press Record, or add an image or PDF…"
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
            {pdf && (
              <div className="flex items-center gap-3 rounded-lg border border-violet-200 bg-violet-50 p-2" data-testid="attached-pdf">
                <div className="grid h-12 w-12 place-items-center rounded bg-white text-xs font-semibold text-violet-700">PDF</div>
                <div className="min-w-0 flex-1 text-xs">
                  <div className="truncate font-medium text-slate-800">{pdf.name}</div>
                  <div className="text-slate-500">{kb(pdf.size)} · answered from its own text</div>
                </div>
                <button className="btn px-2 py-1 text-xs text-slate-600 hover:bg-violet-100" onClick={() => setPdf(null)}>
                  Remove
                </button>
              </div>
            )}
            <input
              ref={picker}
              type="file"
              accept={[...IMAGE_TYPES, "application/pdf", ".pdf"].join(",")}
              className="hidden"
              aria-label="Choose an image or a PDF"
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
                className={`btn border px-3 ${recording ? "border-rose-300 bg-rose-50 text-rose-700" : "border-white/12 bg-white/[0.04] hover:bg-white/[0.08]"}`}
                disabled={(busy && !recording) || !!image || transcribing}
                title={image ? "Remove the image to speak a question" : recording ? "Stop: the text stays in the box" : "Speak your question: it is typed into the box"}
                aria-label={recording ? "Stop recording" : "Record"}
                onClick={toggleRecord}
                aria-pressed={recording}
              >
                {recording ? (
                  <>
                    <span className="h-3 w-3 animate-pulse rounded-sm bg-rose-500" aria-hidden="true" />
                    <span className="tabular-nums">0:{String(recSecs).padStart(2, "0")}</span>
                  </>
                ) : (
                  <svg viewBox="0 0 24 24" className="h-5 w-5" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true">
                    <rect x="9" y="3" width="6" height="11" rx="3" />
                    <path d="M5 11a7 7 0 0 0 14 0M12 18v3" strokeLinecap="round" />
                  </svg>
                )}
              </button>
              {recording && (
                <button type="button" className="btn btn-ghost" onClick={cancelRecord} title="Stop recording and send nothing">
                  Cancel
                </button>
              )}
              <button
                className="btn btn-ghost"
                disabled={busy || recording}
                onClick={() => picker.current?.click()}
                title="Attach an image (PNG, JPEG, WebP, GIF up to 5 MB) or a PDF (up to 10 MB)"
              >
                {image || pdf ? "Change file" : "Add image or PDF"}
              </button>
            </div>
            <p className="text-xs text-slate-500">
              {recording
                ? "Listening: your words go into the box. Stop, check the text, then press Ask."
                : transcribing
                  ? "Turning your recording into text…"
                  : image
                    ? "Image attached: read by the vision model."
                    : modeHelp(mode)}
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
            {levels.length > 1 && (
              <div className="flex flex-wrap items-center gap-1.5" role="group" aria-label="Accuracy">
                <span className="text-xs text-slate-500">Accuracy:</span>
                {levels.map((l) => (
                  <button
                    key={l}
                    type="button"
                    aria-pressed={accuracy === l}
                    disabled={dialOff}
                    title={levelHelp(l)}
                    className={`chip ${accuracy === l ? "bg-indigo-600 text-white" : "bg-slate-100 text-slate-700 hover:bg-slate-200"}`}
                    onClick={() => setAccuracy(l)}
                  >
                    {levelLabel(l)}
                  </button>
                ))}
                <span className="text-xs text-slate-500" data-testid="accuracy-help">
                  {dialOff ? "Applies when NeuroRoute chooses the route (Auto, text)." : levelHelp(accuracy)}
                </span>
              </div>
            )}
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
                Cheapest first; the first route past the dashed line is chosen (blue).
              </p>
              <RouterProbs
                probs={res.router_probs}
                tau={cfg?.levels?.[res.accuracy ?? ""] ?? cfg?.tau ?? 0.8}
                chosen={res.route}
              />
            </div>
          )}
          {panel === "estimate" && res && !res.router_probs && (
            <p className="card text-sm text-slate-600">No router estimate: this answer did not go through the router (forced route, image or cache).</p>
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
