import { useEffect, useState } from "react";
import { ApiError, api, ms, pct } from "../api";
import { routeName } from "../labels";
import type { Benchmark, Pricing, Thousand, ThousandResult } from "../types";

const VOLUMES: [number, string][] = [
  [100_000, "100k"],
  [1_000_000, "1M"],
  [10_000_000, "10M"],
];
const money = (x: number) => (x >= 100 ? `$${Math.round(x).toLocaleString("en-US")}` : `$${x.toFixed(2)}`);

/** Monthly cost at a chosen volume, from the measured per-question costs, and what the same
 * routing would save with a pricier large model (experiments/thousand). */
export function SavingsCard({ a, p, fee, free }: { a: ThousandResult; p?: Pricing; fee: number; free: number }) {
  const [volume, setVolume] = useState(1_000_000);
  // Start on the largest multiplier up to 10x the price, or today's price.
  const [mult, setMult] = useState(() => Math.max(1, ...(p?.curve ?? []).map((c) => c.large_price_x).filter((x) => x <= 10)));
  const nr = a.cost_usd * volume;
  const fx = a.fixed_cost_usd * volume;
  const searches = (p?.web_share ?? 0) * volume;
  const searchFees = Math.max(0, searches - free) * fee;
  const row = p?.curve.find((c) => c.large_price_x === mult);
  return (
    <div className="card space-y-3" data-testid="savings">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h3 className="text-base font-semibold">What would you save?</h3>
        <div className="flex items-center gap-1.5" role="group" aria-label="Questions a month">
          <span className="text-xs text-slate-500">Questions a month:</span>
          {VOLUMES.map(([v, label]) => (
            <button
              key={v}
              type="button"
              aria-pressed={volume === v}
              className={`chip ${volume === v ? "bg-blue-600 text-white" : "bg-slate-100 text-slate-700 hover:bg-slate-200"}`}
              onClick={() => setVolume(v)}
            >
              {label}
            </button>
          ))}
        </div>
      </div>
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
        <div>
          <div className="text-xs text-slate-500">Fixed pipeline (always the large model)</div>
          <div className="text-xl font-bold tabular-nums">{money(fx)}</div>
        </div>
        <div>
          <div className="text-xs text-slate-500">NeuroRoute</div>
          <div className="text-xl font-bold tabular-nums text-blue-900">{money(nr)}</div>
        </div>
        <div>
          <div className="text-xs text-slate-500">Saved every month</div>
          <div className="text-xl font-bold tabular-nums text-emerald-700" data-testid="saved">
            {money(fx - nr)} <span className="text-sm font-medium">({a.cost_saving.saving_pct.toFixed(0)}%)</span>
          </div>
        </div>
      </div>
      <p className="text-xs text-slate-500">
        Model tokens at today&apos;s prices, measured on the {a.n.toLocaleString("en-US")} questions above.
        {p?.web_share != null && (
          <>
            {" "}
            Web search is extra: about {Math.round(searches).toLocaleString("en-US")} searches ({pct(p.web_share, 1)} of
            questions), free up to {free.toLocaleString("en-US")} a month, then ${fee.toFixed(3)} each ({money(searchFees)}
            {searchFees > fx - nr ? ", more than the model saving at today's cheap prices" : ""}).
          </>
        )}
      </p>
      {p && row && (
        <div className="border-t border-slate-200 pt-3" data-testid="pricier">
          <div className="flex flex-wrap items-center gap-1.5" role="group" aria-label="Large model price">
            <span className="text-sm font-medium">With a pricier large model:</span>
            {p.curve.map((c) => (
              <button
                key={c.large_price_x}
                type="button"
                aria-pressed={mult === c.large_price_x}
                className={`chip ${mult === c.large_price_x ? "bg-blue-600 text-white" : "bg-slate-100 text-slate-700 hover:bg-slate-200"}`}
                onClick={() => setMult(c.large_price_x)}
              >
                {c.large_price_x === 1 ? "today's price" : `${c.large_price_x}× the price`}
              </button>
            ))}
          </div>
          <p className="mt-2 text-sm">
            The same routing saves <b className="text-emerald-700">{pct(row.saving, 0)}</b>:{" "}
            {money(row.neuroroute_usd * volume)} instead of {money(row.fixed_usd * volume)} a month. The more the large model
            costs, the more each question kept on the small model is worth.
          </p>
          <p className="text-xs text-slate-500">
            The same {p.n.toLocaleString("en-US")} questions, model tokens re-priced. Accuracy was measured only with
            today&apos;s models ({p.large_model}); another large model would answer differently.
          </p>
        </div>
      )}
    </div>
  );
}

const KINDS: Record<string, string> = { fact: "Trivia", math: "Maths", doc: "Documents" };

/** A saving as words: negative means NeuroRoute cost more than the fixed pipeline. */
const costWords = (pc: number) =>
  Math.abs(pc) < 2 ? "about the same" : pc > 0 ? `${pc.toFixed(0)}% lower` : `${(-pc).toFixed(0)}% higher`;

function CompareRows({ title, rows }: { title: string; rows: [string, ThousandResult][] }) {
  return (
    <div className="overflow-x-auto">
      <table className="w-full text-sm">
        <thead className="text-left text-xs uppercase tracking-wide text-slate-500">
          <tr>
            <th className="py-1 pr-3">{title}</th>
            <th className="py-1 pr-3 text-right">Questions</th>
            <th className="py-1 pr-3 text-right">NeuroRoute</th>
            <th className="py-1 pr-3 text-right">Fixed</th>
            <th className="py-1 text-right">Model cost</th>
          </tr>
        </thead>
        <tbody>
          {rows.map(([name, r]) => (
            <tr key={name} className="border-t border-slate-200">
              <td className="py-1 pr-3">{name}</td>
              <td className="py-1 pr-3 text-right tabular-nums">{r.n}</td>
              <td className="py-1 pr-3 text-right tabular-nums">{pct(r.accuracy, 1)}</td>
              <td className="py-1 pr-3 text-right tabular-nums">{pct(r.fixed_accuracy, 1)}</td>
              <td className="py-1 text-right tabular-nums">{costWords(r.cost_saving.saving_pct)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

/** 1,000 new trivia, maths and document questions, end to end. */
export function ThousandCard({ t }: { t: Thousand }) {
  const a = t.all;
  return (
    <div className="card space-y-3" data-testid="thousand">
      <div>
        <div className="text-xs uppercase tracking-wide text-blue-700">
          {a.n.toLocaleString("en-US")} unseen questions, end to end
        </div>
        <div className="mt-1 text-lg font-semibold">
          {a.cost_saving.saving_pct.toFixed(0)}% lower model cost, accuracy a tie: {pct(a.accuracy, 1)} vs{" "}
          {pct(a.fixed_accuracy, 1)}
        </div>
        <p className="text-sm text-slate-600">
          McNemar p = {a.mcnemar_p.toFixed(2)} (no clear difference); cost 95% CI {a.cost_saving.ci95[0].toFixed(0)}% to{" "}
          {a.cost_saving.ci95[1].toFixed(0)}%. Equal thirds of trivia, maths and document questions; no news or easy ones.
        </p>
      </div>
      <CompareRows title="Question type" rows={Object.entries(t.by_category).map(([k, r]) => [KINDS[k] ?? k, r])} />
      <CompareRows title="Route chosen" rows={Object.entries(t.by_route).map(([k, r]) => [routeName(k), r])} />
      <p className="text-xs text-slate-500">
        Large model + documents is the fixed pipeline&apos;s own call, so extra checks on unsure questions make it dearer
        there. {pct(a.escalation_rate, 1)} of answers escalated; typical time {ms(a.p50_ms)}, slowest 5% {ms(a.p95_ms)} vs{" "}
        {ms(a.fixed_p95_ms)}. Costs are model tokens. Source: experiments/thousand.
      </p>
    </div>
  );
}

export default function BenchmarkPage() {
  const [b, setB] = useState<Benchmark | null>(null);
  const [err, setErr] = useState<{ msg: string; missing: boolean } | null>(null);

  useEffect(() => {
    api.benchmark().then(setB).catch((e) => setErr({ msg: e.message, missing: e instanceof ApiError && e.status === 404 }));
  }, []);

  const none = (
    <div className="card text-sm">
      No benchmark yet. Run <code className="rounded bg-slate-100 px-1">experiments/thousand/run.py</code> to make one.
    </div>
  );
  if (err) return err.missing ? none : <div className="card text-sm text-rose-700">{err.msg}</div>;
  if (!b) return <div className="text-sm text-slate-500">Loading…</div>;
  if (!b.thousand) return none;

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-lg font-semibold">Benchmark</h1>
        <p className="text-sm text-slate-600">
          NeuroRoute against a fixed pipeline (always the large model with documents), on questions it never saw.
        </p>
      </div>
      <ThousandCard t={b.thousand} />
      <SavingsCard
        a={b.thousand.all}
        p={b.pricing}
        fee={b.breakdown?.web_search?.usd_per_search ?? 0}
        free={b.breakdown?.web_search?.free_per_month ?? 0}
      />
    </div>
  );
}
