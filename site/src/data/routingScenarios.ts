/**
 * Typed data for the NeuroRoute page.
 *
 * Two kinds of numbers live here and must not be confused:
 * - MEASURED: the benchmark results and the thresholds the running system uses.
 * - ILLUSTRATIVE: the simulator's confidence scores, cost units and latencies. They show how
 *   the routing logic behaves; they are not measurements of these particular questions.
 */

export type PrimitiveId = "small" | "large" | "docs" | "web" | "calc";

export interface Primitive {
  id: PrimitiveId;
  name: string;
  short: string;
  kind: "model" | "tool";
  role: string;
  fixedPipeline: string;
  neuroRoute: string;
}

export const PRIMITIVES: readonly Primitive[] = [
  {
    id: "small",
    name: "Small model",
    short: "small",
    kind: "model",
    role: "Answers questions it is predicted to get right on its own or with one tool.",
    fixedPipeline: "Never used. Every query goes to the large model.",
    neuroRoute: "First choice whenever the router predicts it clears the bar; most arithmetic and many simple facts end here.",
  },
  {
    id: "large",
    name: "Large model",
    short: "large",
    kind: "model",
    role: "Handles questions the small model is predicted to miss.",
    fixedPipeline: "Runs on every query.",
    neuroRoute: "Chosen up front when the small model is predicted to fail, and the first escalation rung otherwise.",
  },
  {
    id: "docs",
    name: "Document search",
    short: "docs",
    kind: "tool",
    role: "Retrieves passages from an indexed collection and puts them in the prompt.",
    fixedPipeline: "Runs on every query, relevant or not.",
    neuroRoute: "Added when the question is predicted to depend on the collection; skipped otherwise.",
  },
  {
    id: "web",
    name: "Web search",
    short: "web",
    kind: "tool",
    role: "Fetches recent results for questions newer than the models' training data.",
    fixedPipeline: "Not available.",
    neuroRoute: "Chosen for recent events, and included in the final escalation rung.",
  },
  {
    id: "calc",
    name: "Calculator",
    short: "calc",
    kind: "tool",
    role: "Evaluates an arithmetic expression the model writes, exactly.",
    fixedPipeline: "Not available.",
    neuroRoute: "Paired with the small model for arithmetic word problems.",
  },
];

export const primitiveById = (id: PrimitiveId): Primitive => {
  const p = PRIMITIVES.find((x) => x.id === id);
  if (!p) throw new Error(`unknown primitive ${id}`);
  return p;
};

/** MEASURED: the thresholds and caps the running system uses. */
export const THRESHOLDS = {
  /** Router: take the cheapest path whose predicted P(correct) is at least this. */
  route: 0.8,
  /** Confidence check: return the answer if calibrated confidence is at least this. */
  accept: 0.75,
  /** At most this many escalation rungs after the first attempt. */
  maxRungs: 2,
  /** Per-request caps; no new rung starts past them. */
  maxCostUsd: 0.01,
  maxSeconds: 20,
} as const;

/** MEASURED: router v3 against the fixed pipeline, end to end on held-out questions
 * (docs/live-router.json, experiments/router_v3/README.md). The first benchmark, of router v1
 * on 2 December, is in docs/results.md. */
export const BENCHMARK = {
  questions: 359,
  date: "2026-12-07",
  fixed: { accuracy: 86.1, costUsd: 0.000360 },
  neuroRoute: { accuracy: 89.7, costUsd: 0.000222 },
  accuracyGainPts: 3.6,
  costReductionPct: 38,
  mcnemarP: 0.015,
  costCi95: [31, 45] as const,
  withoutCurrentEvents: { questions: 341, fixedAccuracy: 89.7, neuroRouteAccuracy: 89.1, mcnemarP: 0.75, costReductionPct: 37 },
  sourceUrl: "https://github.com/VedMungra/Neuroroute/blob/main/experiments/router_v3/README.md",
} as const;

export type StageKind = "estimate" | "route" | "check" | "escalate" | "exit";
export type CheckOutcome = "pass" | "fail";
export type ExitKind = "confident" | "flagged";

export interface Stage {
  kind: StageKind;
  title: string;
  detail: string;
  primitives: readonly PrimitiveId[];
  /** Calibrated confidence for a check stage, or predicted P(correct) for an estimate. */
  score?: number;
  threshold?: number;
  outcome?: CheckOutcome;
  exit?: ExitKind;
  /** ILLUSTRATIVE incremental cost, in units where one small-model answer = 1.0. */
  costUnits: number;
  /** ILLUSTRATIVE incremental latency in milliseconds. */
  latencyMs: number;
}

export type ScenarioCategory =
  | "Arithmetic check"
  | "Current event"
  | "Private corpus QA"
  | "Multi-hop synthesis"
  | "Low-confidence edge case";

export interface Scenario {
  id: string;
  category: ScenarioCategory;
  query: string;
  stages: readonly Stage[];
}

/** ILLUSTRATIVE: the fixed pipeline's cost and latency in the same units, for comparison. */
export const FIXED_PIPELINE = {
  primitives: ["large", "docs"] as const satisfies readonly PrimitiveId[],
  costUnits: 7.0,
  latencyMs: 1100,
} as const;

const ROUTER: Pick<Stage, "costUnits" | "latencyMs"> = { costUnits: 0, latencyMs: 75 };

export const SCENARIOS: readonly Scenario[] = [
  {
    id: "arithmetic",
    category: "Arithmetic check",
    query: "A recipe needs 2.5 cups of flour per loaf. How many cups for 14 loaves?",
    stages: [
      {
        kind: "estimate",
        title: "Estimate",
        detail: "Numbers and a how-many question. Small model + calculator is predicted to answer correctly.",
        primitives: ["small", "calc"],
        score: 0.93,
        threshold: THRESHOLDS.route,
        ...ROUTER,
      },
      {
        kind: "route",
        title: "Cheapest path",
        detail: "The small model writes 2.5 * 14; the calculator evaluates it exactly.",
        primitives: ["small", "calc"],
        costUnits: 1.1,
        latencyMs: 600,
      },
      {
        kind: "check",
        title: "Confidence check",
        detail: "The answer is a number, as the question needs, and the router was confident.",
        primitives: ["small", "calc"],
        score: 0.91,
        threshold: THRESHOLDS.accept,
        outcome: "pass",
        costUnits: 0,
        latencyMs: 5,
      },
      {
        kind: "exit",
        title: "Early exit",
        detail: "Returns 35. No large model, no document search.",
        primitives: ["small", "calc"],
        exit: "confident",
        costUnits: 0,
        latencyMs: 0,
      },
    ],
  },
  {
    id: "current-event",
    category: "Current event",
    query: "Who won the most recent Formula 1 drivers' championship?",
    stages: [
      {
        kind: "estimate",
        title: "Estimate",
        detail: "\"Most recent\" points past the models' training data. Every path without web search scores low.",
        primitives: ["small", "web"],
        score: 0.86,
        threshold: THRESHOLDS.route,
        ...ROUTER,
      },
      {
        kind: "route",
        title: "Cheapest path",
        detail: "Web search fetches current results; the small model answers from them.",
        primitives: ["small", "web"],
        costUnits: 3.0,
        latencyMs: 1400,
      },
      {
        kind: "check",
        title: "Confidence check",
        detail: "The search returned results and the answer names a driver.",
        primitives: ["small", "web"],
        score: 0.84,
        threshold: THRESHOLDS.accept,
        outcome: "pass",
        costUnits: 0,
        latencyMs: 5,
      },
      {
        kind: "exit",
        title: "Early exit",
        detail: "Returned with its sources. The fixed pipeline has no web search and would answer from stale knowledge.",
        primitives: ["small", "web"],
        exit: "confident",
        costUnits: 0,
        latencyMs: 0,
      },
    ],
  },
  {
    id: "corpus",
    category: "Private corpus QA",
    query: "According to the indexed passages, how did Genghis Khan observe the surrender terms after Samarkand fell?",
    stages: [
      {
        kind: "estimate",
        title: "Estimate",
        detail: "Refers to the collection. Small model + docs scores 0.71; large model + docs scores 0.88.",
        primitives: ["large", "docs"],
        score: 0.88,
        threshold: THRESHOLDS.route,
        ...ROUTER,
      },
      {
        kind: "route",
        title: "Cheapest path above the bar",
        detail: "The large model reads the four closest passages. Here routing picks the same path as the fixed pipeline.",
        primitives: ["large", "docs"],
        costUnits: 7.0,
        latencyMs: 1000,
      },
      {
        kind: "check",
        title: "Confidence check",
        detail: "The router was confident, so one answer and a quick sanity check.",
        primitives: ["large", "docs"],
        score: 0.86,
        threshold: THRESHOLDS.accept,
        outcome: "pass",
        costUnits: 0,
        latencyMs: 5,
      },
      {
        kind: "exit",
        title: "Early exit",
        detail: "Returned with the passages it used. No saving on this question: routing helps across a mix, not on every query.",
        primitives: ["large", "docs"],
        exit: "confident",
        costUnits: 0,
        latencyMs: 0,
      },
    ],
  },
  {
    id: "multi-hop",
    category: "Multi-hop synthesis",
    query: "Which planet did Holst call the Winged Messenger, and how many Earth days is its orbit?",
    stages: [
      {
        kind: "estimate",
        title: "Estimate",
        detail: "Two linked facts. No path clears 0.80; the most likely is small model + web search at 0.74.",
        primitives: ["small", "web"],
        score: 0.74,
        threshold: THRESHOLDS.route,
        ...ROUTER,
      },
      {
        kind: "route",
        title: "Best available path",
        detail: "Because the router is unsure, the small model answers three times so the answers can be compared.",
        primitives: ["small", "web"],
        costUnits: 3.6,
        latencyMs: 1500,
      },
      {
        kind: "check",
        title: "Confidence check",
        detail: "The samples agree on Mercury but disagree on the orbit; a second model rates the answer.",
        primitives: ["small", "web"],
        score: 0.62,
        threshold: THRESHOLDS.accept,
        outcome: "fail",
        costUnits: 0.4,
        latencyMs: 700,
      },
      {
        kind: "escalate",
        title: "Escalate: rung 1",
        detail: "The large model with the same web results.",
        primitives: ["large", "web"],
        costUnits: 4.5,
        latencyMs: 1200,
      },
      {
        kind: "check",
        title: "Confidence check",
        detail: "Consistent answer: Mercury, about 88 days.",
        primitives: ["large", "web"],
        score: 0.83,
        threshold: THRESHOLDS.accept,
        outcome: "pass",
        costUnits: 0,
        latencyMs: 5,
      },
      {
        kind: "exit",
        title: "Exit after one escalation",
        detail: "Escalation cost more than the fixed pipeline here, and got an answer the fixed pipeline could not check.",
        primitives: ["large", "web"],
        exit: "confident",
        costUnits: 0,
        latencyMs: 0,
      },
    ],
  },
  {
    id: "edge-case",
    category: "Low-confidence edge case",
    query: "How is packet mode communication implemented?",
    stages: [
      {
        kind: "estimate",
        title: "Estimate",
        detail: "Vague: general knowledge or the collection? Nothing clears the bar; best is small model + docs at 0.62.",
        primitives: ["small", "docs"],
        score: 0.62,
        threshold: THRESHOLDS.route,
        ...ROUTER,
      },
      {
        kind: "route",
        title: "Best available path",
        detail: "Small model with passages, three samples.",
        primitives: ["small", "docs"],
        costUnits: 2.4,
        latencyMs: 1300,
      },
      {
        kind: "check",
        title: "Confidence check",
        detail: "The samples disagree; the second model is unconvinced.",
        primitives: ["small", "docs"],
        score: 0.48,
        threshold: THRESHOLDS.accept,
        outcome: "fail",
        costUnits: 0.4,
        latencyMs: 700,
      },
      {
        kind: "escalate",
        title: "Escalate: rung 1",
        detail: "The large model with the same passages.",
        primitives: ["large", "docs"],
        costUnits: 7.0,
        latencyMs: 1000,
      },
      {
        kind: "check",
        title: "Confidence check",
        detail: "Better, still under the bar.",
        primitives: ["large", "docs"],
        score: 0.66,
        threshold: THRESHOLDS.accept,
        outcome: "fail",
        costUnits: 0.4,
        latencyMs: 700,
      },
      {
        kind: "escalate",
        title: "Escalate: rung 2",
        detail: "The strongest model with document and web search together. This is the last rung.",
        primitives: ["large", "docs", "web"],
        costUnits: 5.0,
        latencyMs: 3000,
      },
      {
        kind: "check",
        title: "Confidence check",
        detail: "Still under the bar, and the ladder is exhausted.",
        primitives: ["large", "docs", "web"],
        score: 0.71,
        threshold: THRESHOLDS.accept,
        outcome: "fail",
        costUnits: 0,
        latencyMs: 5,
      },
      {
        kind: "exit",
        title: "Exit flagged low confidence",
        detail: "Returns the best answer marked low confidence instead of looping. It is not cached.",
        primitives: ["large", "docs", "web"],
        exit: "flagged",
        costUnits: 0,
        latencyMs: 0,
      },
    ],
  },
];

/**
 * ILLUSTRATIVE: a few keyword rules that map a typed question to the closest sample's routing.
 * This is not the trained router; the page says so wherever it is used.
 */
export function classifyQuery(text: string): Scenario {
  const t = text.toLowerCase();
  const pick = (id: string): Scenario => SCENARIOS.find((s) => s.id === id) ?? (SCENARIOS[0] as Scenario);
  const hasNumber = /\d/.test(t);
  if (hasNumber && (/[+\-*/×÷%^=]/.test(t) || /\b(how many|how much|total|sum|percent|average|times|per)\b/.test(t))) {
    return pick("arithmetic");
  }
  if (/\b(latest|most recent|current|today|this year|now|yesterday|202[5-9])\b/.test(t)) return pick("current-event");
  if (/\b(according to|document|passage|our|internal|the report|the text)\b/.test(t)) return pick("corpus");
  if (/\b(and (what|how|which|who|when)|compare|then|both)\b/.test(t)) return pick("multi-hop");
  return pick("edge-case");
}

export const totals = (stages: readonly Stage[]): { costUnits: number; latencyMs: number } =>
  stages.reduce((acc, s) => ({ costUnits: acc.costUnits + s.costUnits, latencyMs: acc.latencyMs + s.latencyMs }), {
    costUnits: 0,
    latencyMs: 0,
  });
