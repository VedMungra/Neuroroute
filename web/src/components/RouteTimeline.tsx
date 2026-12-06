import { ms, usd } from "../api";
import type { Step } from "../types";

const KIND_STYLE: Record<string, { label: string; cls: string }> = {
  route: { label: "answer", cls: "bg-blue-100 text-blue-800" },
  sample: { label: "sample", cls: "bg-sky-100 text-sky-800" },
  verify: { label: "verifier", cls: "bg-violet-100 text-violet-800" },
  tool: { label: "tool", cls: "bg-emerald-100 text-emerald-800" },
  escalate: { label: "escalate", cls: "bg-amber-100 text-amber-900" },
  fallback: { label: "fallback", cls: "bg-rose-100 text-rose-800" },
  confidence: { label: "confidence", cls: "bg-slate-100 text-slate-700" },
  budget: { label: "budget", cls: "bg-orange-100 text-orange-900" },
  transcribe: { label: "audio", cls: "bg-fuchsia-100 text-fuchsia-800" },
  cache: { label: "cache", cls: "bg-lime-100 text-lime-900" },
};

function describe(s: Step): string {
  const d = (s.detail ?? {}) as Record<string, unknown>;
  if (s.kind === "route" && s.name === "decision") {
    const plan = Array.isArray(d.plan) && d.plan.length > 1 ? ` · plan ${d.plan.join(" → ")}` : "";
    return String(d.reason ?? "") + (d.complexity ? ` · complexity ${d.complexity}` : "") + plan;
  }
  if (s.kind === "confidence") {
    if (d.calibrated == null && !d.skipped && d.answer_check != null)
      return d.answer_check === "ok"
        ? "answer check passed (one vision model, so no second opinion)"
        : `answer check failed: ${d.answer_check}`;
    if (d.skipped)
      return (
        `sampling and verifier skipped (router p ${Number(d.router_p).toFixed(2)} ≥ ${Number(d.skip_above).toFixed(2)})` +
        (d.answer_check == null ? "" : d.answer_check === "ok" ? " · answer check passed" : ` · answer check failed: ${d.answer_check}`)
      );
    return `calibrated ${Number(d.calibrated).toFixed(2)} · raw ${Number(d.raw).toFixed(2)}` +
      (d.agreement != null ? ` · agreement ${Number(d.agreement).toFixed(2)}` : "") +
      (d.verifier != null ? ` · verifier ${Number(d.verifier).toFixed(2)}` : "");
  }
  if (s.kind === "tool") {
    if (d.expr) return `${d.expr} = ${d.value ?? d.error}`;
    const searches = d.searches != null ? ` · ${d.searches} search${d.searches === 1 ? "" : "es"}` : "";
    if (d.error) return `failed: ${d.error}${searches}`;
    return d.hits != null ? `${d.hits} passages` : `${d.results} results${searches}`;
  }
  if (s.kind === "escalate") {
    if (d.reason) return String(d.reason);
    return d.from_confidence == null
      ? "previous rung produced no answer"
      : `confidence ${d.from_confidence} < accept ${d.accept}`;
  }
  if (s.kind === "fallback" || s.kind === "budget") return String(d.reason ?? "");
  if (d.fallback_from) return `served by ${d.tier} (fallback from ${d.fallback_from})`;
  return d.replayed ? "replayed" : "";
}

/** Rung 0 is the route the router chose; each later rung is named by its escalate step
 * (rung 1 is the large model for small routes, but the top model for large ones). */
function rungLabel(r: number, steps: Step[]): string {
  if (r === 0) return "Rung 0 · chosen route";
  const esc = steps.find((s) => s.rung === r && s.kind === "escalate");
  return `Rung ${r} · escalation${esc ? ` to ${esc.name}` : ""}`;
}

export default function RouteTimeline({ steps }: { steps: Step[] }) {
  const rungs = Array.from(new Set(steps.map((s) => s.rung))).sort();
  return (
    <div className="space-y-4">
      {rungs.map((r) => (
        <div key={r}>
          <div className="mb-1.5 text-xs font-semibold uppercase tracking-wide text-slate-500">{rungLabel(r, steps)}</div>
          <ol className="relative space-y-1.5 border-l-2 border-slate-200 pl-4">
            {steps
              .filter((s) => s.rung === r)
              .map((s, i) => {
                const k =
                  s.kind === "route" && s.name === "decision"
                    ? { label: "router", cls: "bg-indigo-100 text-indigo-800" }
                    : (KIND_STYLE[s.kind] ?? { label: s.kind, cls: "bg-slate-100" });
                const text = describe(s);
                return (
                  <li key={i} className="relative text-sm">
                    <span className="absolute -left-[1.4rem] top-1.5 h-2.5 w-2.5 rounded-full border-2 border-[#07090e] bg-slate-400" />
                    <div className="flex flex-wrap items-center gap-2">
                      <span className={`chip ${k.cls}`}>{k.label}</span>
                      <span className="font-medium">{s.name}</span>
                      {s.model && <span className="font-mono text-xs text-slate-500">{s.model}</span>}
                      <span className="ml-auto flex gap-3 font-mono text-xs text-slate-500">
                        {s.tokens_in + s.tokens_out > 0 && <span>{s.tokens_in}→{s.tokens_out} tok</span>}
                        {s.cost_usd > 0 && <span>{usd(s.cost_usd, 6)}</span>}
                        {s.latency_ms > 0 && <span>{ms(s.latency_ms)}</span>}
                      </span>
                    </div>
                    {text && <div className="mt-0.5 text-xs text-slate-600">{text}</div>}
                  </li>
                );
              })}
          </ol>
        </div>
      ))}
    </div>
  );
}
