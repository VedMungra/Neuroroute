import { usd, ms } from "../api";
import type { Answer } from "../types";

/** Live route map: every component NeuroRoute can use, with the path the latest answer took
 * drawn through it, step by step. The path comes from the answer itself (its route, mode,
 * escalation steps, cache flag and serving profile), so it shows what really ran. */

type Box = { x: number; y: number; w: number; title: string; sub: string; kind: "plain" | "decide" | "model" };
const H = 46;

const ROUTES: [string, string, string][] = [
  ["small", "small", "no tool"],
  ["small_math", "small+calc", "calculator"],
  ["small_rag", "small+docs", "Qdrant"],
  ["small_web", "small+web", "Tavily"],
  ["large", "large", "no tool"],
  ["large_rag", "large+docs", "Qdrant"],
];

/** Rung 2's tools for this answer: a calculator route escalates with the calculator, and
 * without web search left today it keeps documents only. */
function rung2Tools(res: Answer | null): string {
  const name = res?.steps.find((s) => s.kind === "escalate" && s.name.startsWith("top"))?.name;
  if (name === "top_math") return "calculator";
  if (name === "top_pdf") return "your PDF";
  if (name === "top_rag") return "documents";
  return "documents + web";
}

function layout(host: string, res: Answer | null): Record<string, Box> {
  const boxes: Record<string, Box> = {
    input: { x: 240, y: 8, w: 200, title: "Question", sub: res?.transcript ? "voice → Whisper (Groq)" : res?.route === "vision" ? "image attached" : res?.route?.endsWith("_pdf") ? "PDF attached" : "text, voice, image or PDF", kind: "plain" },
    cache: { x: 30, y: 78, w: 170, title: "Cache", sub: "Redis · 24 h, web 1 h", kind: "plain" },
    router: { x: 240, y: 78, w: 200, title: "Router v3", sub: "bge-small + ExtraTrees", kind: "decide" },
    vision: { x: 480, y: 78, w: 170, title: "Vision", sub: "Claude Haiku 5.5", kind: "model" },
    m20: { x: 60, y: 228, w: 240, title: "gpt-oss-20b", sub: host, kind: "model" },
    m120: { x: 380, y: 228, w: 240, title: "gpt-oss-120b", sub: host, kind: "model" },
    check: { x: 160, y: 298, w: 360, title: "Confidence check", sub: "samples · verifier · calibrator", kind: "decide" },
    rung1: { x: 30, y: 368, w: 260, title: "Rung 1: gpt-oss-120b", sub: "same tool", kind: "model" },
    rung2: { x: 390, y: 368, w: 260, title: "Rung 2: Claude Haiku 5.5", sub: rung2Tools(res), kind: "model" },
    answer: { x: 160, y: 438, w: 360, title: "Answer", sub: "trace saved", kind: "plain" },
  };
  ROUTES.forEach(([id, title, sub], i) => {
    boxes[id] = { x: 30 + i * 105, y: 158, w: 95, title, sub, kind: "plain" };
  });
  if (res) {
    if (res.confidence != null) boxes.check.sub = `confidence ${Math.round(100 * res.confidence)}%`;
    boxes.answer.sub = res.cached ? "from cache" : `${usd(res.cost_usd, 6)} · ${ms(res.latency_ms)}`;
  }
  return boxes;
}

/** The nodes the answer passed through, in order. */
export function pathOf(res: Answer): string[] {
  if (res.cached) return ["input", "cache", "answer"];
  if (res.route === "vision") return ["input", "vision", "answer"];
  if (res.route?.endsWith("_pdf")) {
    // A PDF is answered from its own passages: no router, the small model first.
    const pdfPath = ["input", "m20", "check"];
    for (const s of res.steps) if (s.kind === "escalate") pdfPath.push(s.name.startsWith("top") ? "rung2" : "rung1");
    return [...pdfPath, "answer"];
  }
  const route = res.route && ROUTES.some(([id]) => id === res.route) ? res.route : null;
  const path = res.mode === "auto" ? ["input", "router"] : ["input"];
  if (route) path.push(route, route.startsWith("small") ? "m20" : "m120");
  if (res.mode === "auto") path.push("check");
  for (const s of res.steps) {
    if (s.kind !== "escalate") continue;
    const id = s.name.startsWith("top") ? "rung2" : "rung1";
    if (!path.includes(id)) path.push(id);
  }
  path.push("answer");
  return path;
}

const cx = (b: Box) => b.x + b.w / 2;

function segment(a: Box, b: Box, aId: string, bId: string): string {
  if (aId === "cache" && bId === "answer") return `M${a.x} ${a.y + H / 2} L12 ${a.y + H / 2} L12 ${b.y + H / 2} L${b.x - 2} ${b.y + H / 2}`;
  if (aId === "vision" && bId === "answer")
    return `M${a.x + a.w} ${a.y + H / 2} L668 ${a.y + H / 2} L668 ${b.y + H / 2} L${b.x + b.w + 2} ${b.y + H / 2}`;
  if (Math.abs(a.y - b.y) < 4) {
    const left = a.x < b.x;
    return `M${left ? a.x + a.w : a.x} ${a.y + H / 2} L${left ? b.x - 2 : b.x + b.w + 2} ${b.y + H / 2}`;
  }
  const x = cx(a);
  if (x >= b.x + 8 && x <= b.x + b.w - 8) return `M${x} ${a.y + H} L${x} ${b.y - 2}`;
  const m = b.y - 12;
  return `M${x} ${a.y + H} L${x} ${m} L${cx(b)} ${m} L${cx(b)} ${b.y - 2}`;
}

const FILL: Record<Box["kind"], string> = {
  plain: "#17181b",
  decide: "#1a1d24",
  model: "#1c1d21",
};
const STROKE: Record<Box["kind"], string> = {
  plain: "#2a2c31",
  decide: "#3a4252",
  model: "#383a40",
};
const STEP = 0.32; // seconds per segment

export default function RouteMap({ res, busy, profile }: { res: Answer | null; busy: boolean; profile: string }) {
  const host = (res?.profile ?? profile) === "economy" ? "DeepInfra · economy" : "Groq · fast";
  const boxes = layout(host, busy ? null : res);
  const path = res && !busy ? pathOf(res) : [];
  const on = new Set(path);
  const segs = path.slice(1).map((id, i) => segment(boxes[path[i]], boxes[id], path[i], id));
  const caption = busy
    ? "Routing: the router is scoring every path…"
    : res
      ? `This answer's path: ${path.filter((p) => p !== "input").length} steps, ${res.escalations} escalation${res.escalations === 1 ? "" : "s"}`
      : "Ask a question to watch its path light up.";

  return (
    <div className="card space-y-2" data-testid="route-map">
      <div className="flex items-center justify-between gap-2">
        <h3 className="text-sm font-semibold">Live route map</h3>
        <span className="text-xs text-slate-500" aria-live="polite">
          {caption}
        </span>
      </div>
      <svg viewBox="0 0 680 496" className="w-full" role="img" aria-label={`Route map. ${caption}`}>
        <defs>
          <marker id="rm-arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse">
            <path d="M2 1L8 5L2 9" fill="none" stroke="context-stroke" strokeWidth="1.6" strokeLinecap="round" />
          </marker>
          <linearGradient id="rm-glow" gradientUnits="userSpaceOnUse" x1="0" y1="0" x2="680" y2="496">
            <stop offset="0" stopColor="#3b82f6" />
            <stop offset="1" stopColor="#3b82f6" />
          </linearGradient>
        </defs>
        {Object.entries(boxes).map(([id, b]) => {
          const lit = on.has(id);
          const idx = path.indexOf(id);
          const dim = path.length > 0 && !lit;
          const pulse = busy && id === "router";
          return (
            <g
              key={`${id}-${res?.trace_id ?? "idle"}`}
              className={`route-node ${pulse ? "route-pulse" : ""}`}
              style={{ opacity: dim ? 0.28 : 1, transitionDelay: lit ? `${idx * STEP}s` : "0s" }}
              data-lit={lit ? "true" : undefined}
            >
              <rect
                x={b.x}
                y={b.y}
                width={b.w}
                height={H}
                rx={10}
                fill={FILL[b.kind]}
                stroke={lit || pulse ? "url(#rm-glow)" : STROKE[b.kind]}
                strokeWidth={lit || pulse ? 2 : 1}
              />
              <text x={cx(b)} y={b.y + 19} textAnchor="middle" fontSize="13" fontWeight="600" fill="#eef1f7">
                {b.title}
              </text>
              <text x={cx(b)} y={b.y + 35} textAnchor="middle" fontSize="11" fill="#8a95ab">
                {b.sub}
              </text>
            </g>
          );
        })}
        <g key={res?.trace_id ?? "idle"}>
          {segs.map((d, i) => (
            <path
              key={i}
              d={d}
              className="route-seg"
              style={{ animationDelay: `${i * STEP}s` }}
              fill="none"
              stroke="url(#rm-glow)"
              strokeWidth={2.5}
              markerEnd="url(#rm-arrow)"
            />
          ))}
          {segs.length > 0 && (
            <circle className="route-dot" r={5} fill="#93c5fd">
              <animateMotion dur={`${segs.length * STEP}s`} fill="freeze" path={segs.join(" ")} />
            </circle>
          )}
        </g>
      </svg>
      <p className="text-xs text-slate-500">
        Blue: this answer's path.
      </p>
    </div>
  );
}
