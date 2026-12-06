import { Bar, BarChart, Cell, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { TOOLTIP } from "../chartTheme";

export function StatCard({ label, value, sub }: { label: string; value: string; sub?: string }) {
  return (
    <div className="card">
      <div className="text-xs font-medium uppercase tracking-wide text-slate-500">{label}</div>
      <div className="mt-1 text-2xl font-bold tabular-nums">{value}</div>
      {sub && <div className="mt-0.5 text-xs text-slate-500">{sub}</div>}
    </div>
  );
}

export function ConfidenceMeter({ value, accept }: { value: number | null; accept: number }) {
  if (value == null) return <span className="text-sm text-slate-500">not scored in this mode</span>;
  const ok = value >= accept;
  return (
    <div className="w-full">
      <div
        className="relative h-2.5 w-full rounded-full bg-slate-200"
        role="meter"
        aria-label="Confidence"
        aria-valuemin={0}
        aria-valuemax={1}
        aria-valuenow={value}
      >
        <div
          className={`h-2.5 rounded-full ${ok ? "bg-emerald-500" : "bg-amber-500"}`}
          style={{ width: `${Math.max(2, value * 100)}%` }}
        />
        <div
          className="absolute -top-1 h-4.5 w-0.5 bg-slate-700"
          style={{ left: `${accept * 100}%` }}
          title={`accept threshold ${accept}`}
        />
      </div>
      <div className="mt-1 flex justify-between text-xs text-slate-500">
        <span>
          Confidence <span className="font-semibold text-slate-800">{Math.round(100 * value)}%</span>
        </span>
        <span>
          {ok ? "above" : "below"} the {Math.round(100 * accept)}% bar{ok ? "" : ", so it escalated or was flagged"}
        </span>
      </div>
    </div>
  );
}

export function RouterProbs({
  probs,
  tau,
  chosen,
}: {
  probs: Record<string, number>;
  tau: number;
  chosen: string | null;
}) {
  const data = Object.entries(probs).map(([route, p]) => ({ route, p }));
  return (
    <ResponsiveContainer width="100%" height={36 * data.length + 30}>
      <BarChart data={data} layout="vertical" margin={{ left: 10, right: 20, top: 5, bottom: 5 }}>
        <XAxis type="number" domain={[0, 1]} tickCount={6} fontSize={11} />
        <YAxis type="category" dataKey="route" width={86} fontSize={12} />
        <Tooltip formatter={(v) => Number(v).toFixed(3)} contentStyle={TOOLTIP} cursor={{ fill: "rgb(255 255 255 / 0.04)" }} />
        <ReferenceLine x={tau} stroke="#8a95ab" strokeDasharray="4 3" label={{ value: `τ ${tau}`, fontSize: 11, position: "top" }} />
        <Bar dataKey="p" radius={[0, 4, 4, 0]}>
          {data.map((d) => (
            <Cell key={d.route} fill={d.route === chosen ? "#3b82f6" : "#383a40"} />
          ))}
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  );
}
