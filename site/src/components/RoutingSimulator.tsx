"use client";

import { type FormEvent, type KeyboardEvent, useEffect, useId, useRef, useState } from "react";
import {
  FIXED_PIPELINE,
  PRIMITIVES,
  type PrimitiveId,
  SCENARIOS,
  type Scenario,
  type Stage,
  THRESHOLDS,
  classifyQuery,
  totals,
} from "@/data/routingScenarios";

type Selection = { kind: "sample"; scenario: Scenario } | { kind: "custom"; query: string; template: Scenario };

const STEP_MS = 800;

function useReducedMotion(): boolean {
  const [reduced, setReduced] = useState(false);
  useEffect(() => {
    const mq = window.matchMedia("(prefers-reduced-motion: reduce)");
    const update = () => setReduced(mq.matches);
    update();
    mq.addEventListener("change", update);
    return () => mq.removeEventListener("change", update);
  }, []);
  return reduced;
}

const fmtMs = (ms: number) => `${Math.round(ms).toLocaleString("en-US")} ms`;

function scoreLine(stage: Stage): { text: string; tone: "ink" | "signal" | "confident" } | null {
  if (stage.score === undefined || stage.threshold === undefined) return null;
  const ok = stage.score >= stage.threshold;
  const cmp = `${stage.score.toFixed(2)} ${ok ? "≥" : "<"} ${stage.threshold.toFixed(2)}`;
  if (stage.kind === "estimate") {
    return ok
      ? { text: `P(correct) ${cmp} · route`, tone: "ink" }
      : { text: `P(correct) ${cmp} · no path clears the bar, run the full check`, tone: "signal" };
  }
  return ok ? { text: `confidence ${cmp} · pass`, tone: "confident" } : { text: `confidence ${cmp} · escalate`, tone: "signal" };
}

function stageTone(stage: Stage): "ink" | "signal" | "confident" {
  if (stage.kind === "escalate" || stage.outcome === "fail" || stage.exit === "flagged") return "signal";
  if (stage.exit === "confident" || stage.outcome === "pass") return "confident";
  return "ink";
}

const TONE_TEXT = { ink: "text-ink", signal: "text-signal", confident: "text-confident" } as const;
const TONE_MARK = { ink: "bg-paper border-ink", signal: "bg-signal border-signal", confident: "bg-confident border-confident" } as const;
const TONE_FILL = { ink: "bg-ink text-paper", signal: "bg-signal text-white", confident: "bg-confident text-white" } as const;

function Bar({ label, value, max, display, muted }: { label: string; value: number; max: number; display: string; muted?: boolean }) {
  const pct = max > 0 ? Math.min(100, (100 * value) / max) : 0;
  return (
    <div className="grid grid-cols-[7.5rem_1fr_5.5rem] items-center gap-3 text-sm">
      <span className="text-ink-2">{label}</span>
      <span className="relative h-2 border border-rule bg-surface" aria-hidden="true">
        <span
          className={`absolute inset-y-0 left-0 transition-[width] duration-500 ${muted ? "bg-rule-strong" : "bg-ink"}`}
          style={{ width: `${pct}%` }}
        />
      </span>
      <span className="text-right font-mono text-xs">{display}</span>
    </div>
  );
}

export default function RoutingSimulator() {
  const first = SCENARIOS[0] as Scenario;
  const [selection, setSelection] = useState<Selection>({ kind: "sample", scenario: first });
  const [revealed, setRevealed] = useState(0);
  const [playing, setPlaying] = useState(true);
  const [run, setRun] = useState(0);
  const [draft, setDraft] = useState("");
  const [error, setError] = useState<string | null>(null);
  const reduced = useReducedMotion();
  const tabRefs = useRef<(HTMLButtonElement | null)[]>([]);
  const ids = useId();

  const scenario = selection.kind === "sample" ? selection.scenario : selection.template;
  const stages = scenario.stages;
  const shown = stages.slice(0, revealed);
  const current = shown.at(-1);
  const sums = totals(shown);
  const done = revealed >= stages.length;

  // Restart the walk-through whenever the selection changes or Replay is pressed.
  useEffect(() => {
    setRevealed(reduced ? stages.length : 1);
    setPlaying(!reduced);
  }, [selection, run, reduced, stages.length]);

  useEffect(() => {
    if (!playing || done) return;
    const t = window.setTimeout(() => setRevealed((r) => Math.min(stages.length, r + 1)), STEP_MS);
    return () => window.clearTimeout(t);
  }, [playing, done, revealed, stages.length]);

  const selectSample = (s: Scenario) => {
    setError(null);
    setSelection({ kind: "sample", scenario: s });
  };

  const onTabKey = (e: KeyboardEvent<HTMLButtonElement>, index: number) => {
    const last = SCENARIOS.length - 1;
    const next =
      e.key === "ArrowDown" || e.key === "ArrowRight"
        ? index === last ? 0 : index + 1
        : e.key === "ArrowUp" || e.key === "ArrowLeft"
          ? index === 0 ? last : index - 1
          : e.key === "Home"
            ? 0
            : e.key === "End"
              ? last
              : null;
    if (next === null) return;
    e.preventDefault();
    const s = SCENARIOS[next];
    if (s) {
      selectSample(s);
      tabRefs.current[next]?.focus();
    }
  };

  const onSubmit = (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    const q = draft.trim();
    if (q.length < 3) {
      setError("Type a question first.");
      return;
    }
    setError(null);
    setSelection({ kind: "custom", query: q, template: classifyQuery(q) });
  };

  const active = new Set<PrimitiveId>(current?.primitives ?? []);
  const activeTone = current ? stageTone(current) : "ink";
  const max = Math.max(FIXED_PIPELINE.costUnits, totals(stages).costUnits);
  const maxMs = Math.max(FIXED_PIPELINE.latencyMs, totals(stages).latencyMs);
  const selectedIndex = selection.kind === "sample" ? SCENARIOS.findIndex((s) => s.id === selection.scenario.id) : -1;
  const panelId = `${ids}-panel`;

  return (
    <div className="grid border border-ink bg-[#fcfbf8] lg:grid-cols-[minmax(0,1fr)_minmax(0,1.4fr)]">
      <div className="border-b border-ink p-6 lg:border-b-0 lg:border-r">
        <p className="eyebrow" id={`${ids}-samples`}>
          Sample questions
        </p>
        <div role="tablist" aria-labelledby={`${ids}-samples`} aria-orientation="vertical" className="mt-3 grid gap-2">
          {SCENARIOS.map((s, i) => {
            const selected = i === selectedIndex;
            return (
              <button
                key={s.id}
                ref={(el) => {
                  tabRefs.current[i] = el;
                }}
                id={`${ids}-tab-${s.id}`}
                type="button"
                role="tab"
                aria-selected={selected}
                aria-controls={panelId}
                tabIndex={selected || (selectedIndex === -1 && i === 0) ? 0 : -1}
                onClick={() => selectSample(s)}
                onKeyDown={(e) => onTabKey(e, i)}
                className={`grid grid-cols-[1fr_auto] items-start gap-3 border px-3 py-2.5 text-left text-sm transition-colors ${
                  selected ? "border-ink bg-surface" : "border-rule-strong hover:border-ink"
                }`}
              >
                <span>{s.query}</span>
                <span className="whitespace-nowrap pt-0.5 font-mono text-[11px] text-ink-3">{s.category}</span>
              </button>
            );
          })}
        </div>

        <form onSubmit={onSubmit} className="mt-6" noValidate>
          <label htmlFor={`${ids}-q`} className="eyebrow">
            Or type your own
          </label>
          <div className="mt-2 flex gap-2">
            <input
              id={`${ids}-q`}
              value={draft}
              onChange={(e) => {
                setDraft(e.target.value);
                if (error) setError(null);
              }}
              maxLength={300}
              placeholder="e.g. What is 18% of 2,450?"
              aria-invalid={error ? true : undefined}
              aria-describedby={error ? `${ids}-err` : `${ids}-note`}
              className="min-w-0 flex-1 border border-rule-strong bg-white px-3 py-2 text-sm placeholder:text-ink-3"
            />
            <button type="submit" className="border border-ink bg-ink px-4 py-2 text-sm font-semibold text-paper hover:bg-[#2a2a28]">
              Route
            </button>
          </div>
          <p id={`${ids}-err`} role="alert" className="mt-1.5 min-h-5 text-sm text-signal">
            {error}
          </p>
        </form>

        <p id={`${ids}-note`} className="mt-4 border-t border-rule pt-4 text-xs leading-relaxed text-ink-3">
          Illustrative routing logic. Confidence scores, cost units and latencies show how the router behaves; they are not
          measurements of these questions. Your own question is matched to the closest sample by a few keyword rules in
          this page, not the trained router. The measured result is <span className="font-mono">−38%</span> model cost
          and <span className="font-mono">89.7%</span> against 86.1% accuracy against a fixed pipeline.
        </p>
      </div>

      <div
        id={panelId}
        role="tabpanel"
        aria-labelledby={selection.kind === "sample" ? `${ids}-tab-${selection.scenario.id}` : undefined}
        aria-label={selection.kind === "custom" ? "Your question's route" : undefined}
        className="p-6"
      >
        <p className="eyebrow">{selection.kind === "custom" ? "Your question" : scenario.category}</p>
        <p className="mt-1.5 text-lg font-semibold leading-snug">
          {selection.kind === "custom" ? selection.query : scenario.query}
        </p>
        {selection.kind === "custom" && (
          <p className="mt-2 inline-block border border-rule-strong px-2 py-0.5 font-mono text-xs text-ink-2">
            matched to: {scenario.category} (keyword rules, illustrative)
          </p>
        )}

        <ul className="mt-5 grid grid-cols-5 border border-rule-strong" aria-label="Primitives in the current step">
          {PRIMITIVES.map((p) => {
            const on = active.has(p.id);
            return (
              <li
                key={p.id}
                className={`border-r border-rule px-1 py-2.5 text-center font-mono text-[11px] leading-tight transition-colors last:border-r-0 ${
                  on ? TONE_FILL[activeTone] : "text-ink-3"
                }`}
              >
                {p.name}
                <span className="sr-only">{on ? " (in use)" : ""}</span>
              </li>
            );
          })}
        </ul>

        <div className="mt-4 flex flex-wrap items-center gap-2 text-xs">
          <button
            type="button"
            onClick={() => setRun((r) => r + 1)}
            className="border border-rule-strong px-2.5 py-1 font-mono hover:border-ink"
          >
            Replay
          </button>
          <button
            type="button"
            onClick={() => {
              setPlaying(false);
              setRevealed((r) => Math.min(stages.length, r + 1));
            }}
            disabled={done}
            className="border border-rule-strong px-2.5 py-1 font-mono hover:border-ink disabled:opacity-40"
          >
            Next step
          </button>
          <button
            type="button"
            onClick={() => {
              setPlaying(false);
              setRevealed(stages.length);
            }}
            disabled={done}
            className="border border-rule-strong px-2.5 py-1 font-mono hover:border-ink disabled:opacity-40"
          >
            Show all
          </button>
          <span className="ml-auto font-mono text-ink-3" aria-live="polite">
            step {Math.max(revealed, 0)} / {stages.length}
          </span>
        </div>

        <ol className="mt-5 border-l border-rule-strong" aria-live="polite" aria-relevant="additions">
          {shown.map((s, i) => {
            const tone = stageTone(s);
            const score = scoreLine(s);
            return (
              <li key={`${scenario.id}-${i}`} className="relative pb-4 pl-6 last:pb-0">
                <span className={`absolute -left-[5px] top-[7px] size-[9px] border ${TONE_MARK[tone]}`} aria-hidden="true" />
                <p className={`font-mono text-xs font-semibold uppercase tracking-wider ${TONE_TEXT[tone]}`}>
                  {String(i + 1).padStart(2, "0")} · {s.title}
                </p>
                <p className="text-sm text-ink-2">{s.detail}</p>
                {score && <p className={`mt-1 font-mono text-xs ${TONE_TEXT[score.tone]}`}>{score.text}</p>}
              </li>
            );
          })}
        </ol>

        <div className="mt-6 space-y-2.5 border-t border-rule pt-4">
          <p className="eyebrow">Cost and latency so far (illustrative units)</p>
          <Bar label="This path, cost" value={sums.costUnits} max={max} display={`${sums.costUnits.toFixed(1)} u`} />
          <Bar label="Fixed, cost" value={FIXED_PIPELINE.costUnits} max={max} display={`${FIXED_PIPELINE.costUnits.toFixed(1)} u`} muted />
          <Bar label="This path, time" value={sums.latencyMs} max={maxMs} display={fmtMs(sums.latencyMs)} />
          <Bar label="Fixed, time" value={FIXED_PIPELINE.latencyMs} max={maxMs} display={fmtMs(FIXED_PIPELINE.latencyMs)} muted />
          {done && (
            <p className="pt-1 text-sm text-ink-2">
              {sums.costUnits < FIXED_PIPELINE.costUnits
                ? `This path used about ${Math.round(100 * (1 - sums.costUnits / FIXED_PIPELINE.costUnits))}% less than the fixed pipeline.`
                : sums.costUnits === FIXED_PIPELINE.costUnits
                  ? "Same cost as the fixed pipeline: routing chose the heavy path because the cheap ones were unlikely to be right."
                  : `This path cost more than the fixed pipeline: escalation is the price of not returning a weak answer. The ${THRESHOLDS.maxRungs}-rung limit and per-request caps bound it.`}
            </p>
          )}
        </div>
      </div>
    </div>
  );
}
