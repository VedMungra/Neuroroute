import { BENCHMARK, THRESHOLDS } from "@/data/routingScenarios";

export default function Hero() {
  return (
    <section id="top" className="border-b border-rule">
      <div className="mx-auto grid max-w-6xl gap-12 px-6 pb-14 pt-16 md:grid-cols-[1.6fr_1fr] md:items-end md:pt-24">
        <div>
          <p className="eyebrow">Self-optimizing AI inference</p>
          <h1 className="mt-3 text-5xl font-bold leading-none tracking-[-0.035em] sm:text-7xl">NeuroRoute</h1>
          <p className="mt-6 max-w-[36em] text-lg leading-relaxed text-ink-2">
            For each incoming question, a learned router selects the cheapest model-and-tool path likely to answer it
            accurately, combining small or large language models, document search, web search, or a calculator. It
            evaluates confidence and escalates to heavier models or more tools only when needed, instead of running every
            query through one fixed, expensive pipeline.
          </p>
          <p className="mt-6 font-mono text-sm text-ink-2">
            route if <span className="text-ink">P(correct) ≥ {THRESHOLDS.route.toFixed(2)}</span> · return if{" "}
            <span className="text-ink">confidence ≥ {THRESHOLDS.accept.toFixed(2)}</span> · else{" "}
            <span className="text-signal">escalate</span>
          </p>
        </div>

        <aside aria-labelledby="hero-results" className="border-t-2 border-ink">
          <h2 id="hero-results" className="sr-only">
            Measured results
          </h2>
          <dl>
            <div className="grid grid-cols-[9.5rem_1fr] items-baseline gap-4 border-b border-rule py-4">
              <dt className="whitespace-nowrap font-mono text-3xl font-semibold tracking-tight">+{BENCHMARK.accuracyGainPts} pts</dt>
              <dd className="text-sm text-ink-2">accuracy, compared with a fixed pipeline</dd>
            </div>
            <div className="grid grid-cols-[9.5rem_1fr] items-baseline gap-4 border-b border-rule py-4">
              <dt className="whitespace-nowrap font-mono text-3xl font-semibold tracking-tight">−{BENCHMARK.costReductionPct}%</dt>
              <dd className="text-sm text-ink-2">cost, compared with the same fixed pipeline</dd>
            </div>
          </dl>
          <p className="pt-3 text-xs text-ink-3">
            Measured on {BENCHMARK.questions} held-out questions. Method and caveats under{" "}
            <a href="#benchmarks" className="underline underline-offset-2">
              Benchmarks
            </a>
            .
          </p>
        </aside>
      </div>
    </section>
  );
}
