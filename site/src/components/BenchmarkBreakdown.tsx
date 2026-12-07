import { BENCHMARK } from "@/data/routingScenarios";

const W = 560;
const LABEL = 150;
const BAR_H = 26;

function PairChart({
  title,
  unit,
  fixed,
  ours,
  delta,
  better,
  format,
}: {
  title: string;
  unit: string;
  fixed: number;
  ours: number;
  delta: string;
  better: "higher" | "lower";
  format: (v: number) => string;
}) {
  const max = Math.max(fixed, ours) * 1.08;
  const scale = (v: number) => ((W - LABEL - 90) * v) / max;
  const rows = [
    { label: "Fixed pipeline", value: fixed, fill: "#b9b5a9" },
    { label: "NeuroRoute", value: ours, fill: "#141413" },
  ];
  return (
    <figure className="border border-ink p-6">
      <figcaption className="flex items-baseline justify-between gap-4">
        <span className="eyebrow">{title}</span>
        <span className="font-mono text-2xl font-semibold tracking-tight text-signal">{delta}</span>
      </figcaption>
      <svg
        viewBox={`0 0 ${W} ${rows.length * (BAR_H + 18) + 8}`}
        className="mt-5 w-full"
        role="img"
        aria-label={`${title}: fixed pipeline ${format(fixed)}, NeuroRoute ${format(ours)} (${better} is better).`}
      >
        {rows.map((r, i) => {
          const y = 4 + i * (BAR_H + 18);
          return (
            <g key={r.label}>
              <text x={0} y={y + BAR_H / 2} dominantBaseline="central" fontSize="13" fill="#4a4944">
                {r.label}
              </text>
              <rect x={LABEL} y={y} width={scale(r.value)} height={BAR_H} fill={r.fill} />
              <text
                x={LABEL + scale(r.value) + 8}
                y={y + BAR_H / 2}
                dominantBaseline="central"
                fontSize="13"
                fontFamily="var(--font-jetbrains), monospace"
                fill="#141413"
              >
                {format(r.value)}
              </text>
            </g>
          );
        })}
      </svg>
      <p className="mt-3 font-mono text-xs text-ink-3">
        {unit} · {better} is better
      </p>
    </figure>
  );
}

export default function BenchmarkBreakdown() {
  const b = BENCHMARK;
  const w = b.withoutCurrentEvents;
  return (
    <div className="space-y-8">
      <div className="grid gap-6 lg:grid-cols-2">
        <PairChart
          title="Accuracy"
          unit={`share of ${b.questions} held-out questions answered correctly`}
          fixed={b.fixed.accuracy}
          ours={b.neuroRoute.accuracy}
          delta={`+${b.accuracyGainPts} pts`}
          better="higher"
          format={(v) => `${v.toFixed(1)}%`}
        />
        <PairChart
          title="Model cost per question"
          unit="USD of model tokens per question"
          fixed={b.fixed.costUsd}
          ours={b.neuroRoute.costUsd}
          delta={`−${b.costReductionPct}%`}
          better="lower"
          format={(v) => `$${v.toFixed(6)}`}
        />
      </div>

      <div className="grid gap-8 border-t border-ink pt-6 md:grid-cols-3">
        <div>
          <p className="eyebrow">Method</p>
          <p className="mt-2 text-sm text-ink-2">
            {b.questions} held-out questions that no router was trained on, end to end, run on {b.date}. The fixed pipeline
            sends every question to the large model with document search. Both are scored the same way.
          </p>
        </div>
        <div>
          <p className="eyebrow">Significance</p>
          <p className="mt-2 text-sm text-ink-2">
            Accuracy difference: McNemar exact test, <span className="font-mono">p = {b.mcnemarP}</span>. Cost saving: bootstrap
            95% interval <span className="font-mono">{b.costCi95[0]}% to {b.costCi95[1]}%</span>. Costs count model tokens;
            web search fees are reported separately.
          </p>
        </div>
        <div>
          <p className="eyebrow text-signal">Caveat</p>
          <p className="mt-2 text-sm text-ink-2">
            Much of the accuracy gain comes from current-event questions, which the fixed pipeline cannot answer without web
            search. Without them ({w.questions} questions), accuracy is comparable ({w.neuroRouteAccuracy}% vs{" "}
            {w.fixedAccuracy}%, <span className="font-mono">p = {w.mcnemarP}</span>) and the cost is still {w.costReductionPct}%
            lower.
          </p>
        </div>
      </div>
      <p className="text-xs text-ink-3">
        Full tables and per-category results:{" "}
        <a href={b.sourceUrl} className="underline underline-offset-2" target="_blank" rel="noreferrer">
          docs/results.md
        </a>
        .
      </p>
    </div>
  );
}
