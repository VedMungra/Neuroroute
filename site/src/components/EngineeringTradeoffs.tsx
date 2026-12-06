import { THRESHOLDS } from "@/data/routingScenarios";

interface Note {
  label: string;
  title: string;
  body: React.ReactNode;
  tone?: "signal";
}

const NOTES: readonly Note[] = [
  {
    label: "Calibration",
    title: "Confident wrong answers get through",
    tone: "signal",
    body: (
      <>
        Agreement between samples and a second model&apos;s rating are signals, not proof. A model can be consistently and
        confidently wrong, and an answer scoring <span className="font-mono">≥ {THRESHOLDS.accept.toFixed(2)}</span> is
        returned without escalation. Calibrating raw scores on held-out questions makes the number honest on average; it does
        not catch an individual confident mistake.
      </>
    ),
  },
  {
    label: "Overhead",
    title: "The router costs time on trivial prompts",
    body: (
      <>
        Every request is embedded and scored for every path before any model runs, about{" "}
        <span className="font-mono">75 ms</span> on a CPU. For a one-line question the small model would have answered
        anyway, that step is pure latency with nothing to save.
      </>
    ),
  },
  {
    label: "Tail latency",
    title: "Escalation is bounded, not free",
    body: (
      <>
        Extra checks run only when the router is unsure. Escalation stops after{" "}
        <span className="font-mono">{THRESHOLDS.maxRungs}</span> rungs, and no new rung starts past{" "}
        <span className="font-mono">${THRESHOLDS.maxCostUsd}</span> or{" "}
        <span className="font-mono">{THRESHOLDS.maxSeconds} s</span> per request. An answer that never clears the bar is
        returned flagged as low confidence instead of looping. In the benchmark, p95 latency showed no clear change against
        the fixed pipeline; the interval was wide.
      </>
    ),
  },
  {
    label: "Where it helps",
    title: "Mixed traffic, not uniformly hard traffic",
    body: (
      <>
        Savings come from questions a cheap path answers correctly. When most queries are easy, most never touch the large
        model; when every query is hard, routing falls back to roughly the fixed pipeline plus the router&apos;s overhead.
      </>
    ),
  },
];

export default function EngineeringTradeoffs() {
  return (
    <div className="grid border-t border-ink md:grid-cols-2">
      {NOTES.map((n, i) => (
        <article
          key={n.title}
          className={`border-b border-rule py-6 ${i % 2 === 0 ? "md:pr-8" : "md:border-l md:pl-8"}`}
        >
          <p className={`eyebrow ${n.tone === "signal" ? "text-signal" : ""}`}>{n.label}</p>
          <h3 className="mt-1.5 text-lg font-semibold tracking-tight">{n.title}</h3>
          <p className="mt-2 text-[15px] leading-relaxed text-ink-2">{n.body}</p>
        </article>
      ))}
    </div>
  );
}
