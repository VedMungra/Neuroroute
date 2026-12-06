"use client";

import { type KeyboardEvent, useId, useRef, useState } from "react";
import { PRIMITIVES, THRESHOLDS } from "@/data/routingScenarios";

export default function ArchitectureComparison() {
  const [index, setIndex] = useState(0);
  const tabs = useRef<(HTMLButtonElement | null)[]>([]);
  const ids = useId();
  const selected = PRIMITIVES[index] ?? PRIMITIVES[0];

  const onKey = (e: KeyboardEvent<HTMLButtonElement>) => {
    const last = PRIMITIVES.length - 1;
    const next =
      e.key === "ArrowRight" ? (index === last ? 0 : index + 1)
      : e.key === "ArrowLeft" ? (index === 0 ? last : index - 1)
      : e.key === "Home" ? 0
      : e.key === "End" ? last
      : null;
    if (next === null) return;
    e.preventDefault();
    setIndex(next);
    tabs.current[next]?.focus();
  };

  return (
    <div className="space-y-10">
      <div className="grid border border-ink md:grid-cols-2">
        <div className="p-7">
          <p className="eyebrow">Baseline</p>
          <h3 className="mt-1.5 text-xl font-semibold tracking-tight">Fixed pipeline</h3>
          <pre className="mt-4 whitespace-pre-wrap border border-rule bg-surface px-4 py-3 font-mono text-[13px] leading-7">
{`query
  → large model + document search
  → answer`}
          </pre>
          <p className="mt-4 text-sm text-ink-2">
            The same path for every query: the heaviest model and retrieval, whether or not the question needs them, and no
            signal for when an answer is weak.
          </p>
        </div>
        <div className="border-t border-ink p-7 md:border-l md:border-t-0">
          <p className="eyebrow">NeuroRoute</p>
          <h3 className="mt-1.5 text-xl font-semibold tracking-tight">Learned router + confidence check</h3>
          <pre className="mt-4 whitespace-pre-wrap border border-rule bg-surface px-4 py-3 font-mono text-[13px] leading-7">
            {"query\n  → router: P(correct) for each path\n  → cheapest path with P ≥ "}
            {THRESHOLDS.route.toFixed(2)}
            {"\n  → confidence check\n      ≥ "}
            {THRESHOLDS.accept.toFixed(2)}
            {"  return early\n      < "}
            {THRESHOLDS.accept.toFixed(2)}
            {"  "}
            <span className="text-signal">escalate one rung</span>
            {` (max ${THRESHOLDS.maxRungs})`}
          </pre>
          <p className="mt-4 text-sm text-ink-2">
            Each question gets its own path through the same primitives, is scored before it is returned, and moves up only
            when the score is low.
          </p>
        </div>
      </div>

      <div>
        <p className="eyebrow" id={`${ids}-label`}>
          Compare by primitive
        </p>
        <div role="tablist" aria-labelledby={`${ids}-label`} className="mt-3 flex flex-wrap border-b border-ink">
          {PRIMITIVES.map((p, i) => (
            <button
              key={p.id}
              ref={(el) => {
                tabs.current[i] = el;
              }}
              id={`${ids}-tab-${p.id}`}
              role="tab"
              type="button"
              aria-selected={i === index}
              aria-controls={`${ids}-panel`}
              tabIndex={i === index ? 0 : -1}
              onClick={() => setIndex(i)}
              onKeyDown={onKey}
              className={`-mb-px border border-b-0 px-4 py-2 font-mono text-xs transition-colors ${
                i === index ? "border-ink bg-ink text-paper" : "border-transparent text-ink-2 hover:text-ink"
              }`}
            >
              {p.name}
            </button>
          ))}
        </div>
        {selected && (
          <div
            id={`${ids}-panel`}
            role="tabpanel"
            aria-labelledby={`${ids}-tab-${selected.id}`}
            className="grid border border-t-0 border-ink md:grid-cols-[1fr_1fr_1fr]"
          >
            <div className="p-5">
              <p className="eyebrow">{selected.kind === "model" ? "Model" : "Tool"}</p>
              <p className="mt-1.5 text-sm">{selected.role}</p>
            </div>
            <div className="border-t border-rule p-5 md:border-l md:border-t-0">
              <p className="eyebrow">Fixed pipeline</p>
              <p className="mt-1.5 text-sm text-ink-2">{selected.fixedPipeline}</p>
            </div>
            <div className="border-t border-rule p-5 md:border-l md:border-t-0">
              <p className="eyebrow text-signal">NeuroRoute</p>
              <p className="mt-1.5 text-sm text-ink-2">{selected.neuroRoute}</p>
            </div>
          </div>
        )}
      </div>

      <div className="overflow-x-auto">
        <table className="w-full min-w-[640px] border-collapse text-sm">
          <caption className="eyebrow pb-3 text-left">All five primitives</caption>
          <thead>
            <tr className="border-b border-ink text-left">
              <th scope="col" className="eyebrow py-2 pr-4 font-medium">Primitive</th>
              <th scope="col" className="eyebrow py-2 pr-4 font-medium">Fixed pipeline</th>
              <th scope="col" className="eyebrow py-2 font-medium">NeuroRoute</th>
            </tr>
          </thead>
          <tbody>
            {PRIMITIVES.map((p) => (
              <tr key={p.id} className="border-b border-rule align-top">
                <th scope="row" className="whitespace-nowrap py-3 pr-4 text-left font-semibold">{p.name}</th>
                <td className="py-3 pr-4 text-ink-2">{p.fixedPipeline}</td>
                <td className="py-3 text-ink-2">{p.neuroRoute}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
