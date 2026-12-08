export interface Step {
  idx?: number;
  kind: string;
  name: string;
  model: string | null;
  provider: string | null;
  rung: number;
  tokens_in: number;
  tokens_out: number;
  cost_usd: number;
  latency_ms: number;
  detail: Record<string, unknown> | null;
}

export interface Source {
  type: "doc" | "web";
  title: string;
  url?: string;
  text: string;
  score?: number;
}

export interface Answer {
  trace_id: string;
  query: string;
  answer: string;
  mode: string;
  route: string | null;
  final_route: string | null;
  confidence: number | null;
  low_confidence: boolean;
  escalations: number;
  cost_usd: number;
  latency_ms: number;
  reason: string;
  cached: boolean;
  fallback: boolean;
  used_large: boolean;
  transcript?: string | null;
  router_probs?: Record<string, number> | null;
  sources: Source[];
  steps: Step[];
  /** The router's estimate before anything runs (auto mode only). */
  complexity?: "easy" | "moderate" | "high-risk" | "vision" | null;
  /** The chosen route, then the rungs it escalates to if the confidence check fails. */
  plan?: string[];
  /** Serving profile: "fast" (default) or "economy" (same models, cheaper and slower host). */
  risk?: string | null; // medical | legal | financial | security | self_harm
  profile?: string;
  /** The accuracy dial's level: cheapest, balanced (default) or careful. */
  accuracy?: string;
  /** "Why this route": the closest practice questions and the routes that got each right. */
  similar?: SimilarQuestion[];
}

export interface SimilarQuestion {
  question: string;
  similarity: number;
  kind: string;
  right: string[];
}

/** The accuracy dial measured on held-out questions (experiments/accuracy_dial). */
export interface AccuracyDial {
  n: number;
  note: string;
  fixed: { accuracy: number; model_usd: number };
  levels: Record<string, number>;
  curve: { tau: number; accuracy: number; model_usd: number; saving_vs_fixed: number; small_share: number }[];
}

/** 1,000 more unseen questions, end to end (experiments/thousand). */
export interface ThousandResult {
  n: number;
  accuracy: number;
  fixed_accuracy: number;
  cost_usd: number;
  fixed_cost_usd: number;
  mcnemar_p: number;
  cost_saving: { saving_pct: number; ci95: number[] };
  large_share: number;
  escalation_rate: number;
  p50_ms: number;
  p95_ms: number;
  fixed_p95_ms: number;
}
export interface Thousand {
  all: ThousandResult;
  by_category: Record<string, ThousandResult>;
  by_route: Record<string, ThousandResult>;
}

/** The same routing decisions re-priced with a pricier large model (experiments/pricing). */
export interface Pricing {
  n: number;
  basis: string;
  large_model: string;
  large_share: number;
  web_share?: number;
  curve: { large_price_x: number; neuroroute_usd: number; fixed_usd: number; saving: number }[];
}

export interface TraceSummary extends Omit<Answer, "trace_id" | "steps" | "transcript"> {
  id: string;
  created_at: string;
  input_kind: string;
  baseline_cost_usd: number;
  status: string;
  steps?: Step[];
}

export interface Metrics {
  requests: number;
  answered?: number;
  errors?: number;
  error_rate?: number;
  cost_usd?: number;
  search_fees_usd?: number;
  searches?: number;
  compared?: number; // routed text questions in the cost comparison
  model_cost_usd?: number; // their model cost (no search fees, no transcription)
  baseline_cost_usd?: number; // the fixed pipeline's cost for the same questions
  cost_saved_usd?: number | null;
  cost_saved_pct?: number | null;
  avg_cost_usd?: number;
  p50_ms?: number;
  p95_ms?: number;
  max_ms?: number;
  escalation_rate?: number;
  large_avoided_rate?: number;
  cache_hit_rate?: number;
  low_confidence_rate?: number;
  route_mix?: Record<string, number>;
  fallbacks_by_provider?: Record<string, number>;
  benchmark_headline?: string;
  router_headline?: string; // the live router's held-out result (docs/live-router.json)
  feedback?: { right: number; wrong: number }; // askers' verdicts in this window
}

export interface StrategySummary {
  n: number;
  accuracy: number;
  per_category: Record<string, number>;
  avg_cost_usd: number;
  p50_ms: number;
  p95_ms: number;
  large_calls_rate: number;
  escalation_rate: number;
}

export interface LiveRouterResult {
  n: number;
  accuracy: number;
  fixed_accuracy: number;
  cost_usd: number;
  fixed_cost_usd: number;
  mcnemar_p: number;
  cost_saving: { saving_pct: number; ci95: [number, number] };
  large_share: number;
  escalation_rate: number;
  web_share: number;
  p50_ms: number;
  p95_ms: number;
  fixed_p95_ms: number;
}

/** The router now live, measured end to end on held-out questions after the first benchmark. */
export interface LiveRouter {
  router: string;
  since: string;
  headline: string;
  all: LiveRouterResult;
  without_current_events: LiveRouterResult;
  by_set: Record<string, LiveRouterResult>;
  by_category: Record<string, { n: number; accuracy: number; fixed_accuracy: number }>;
  source: string;
}

export interface Benchmark {
  live_router?: LiveRouter;
  accuracy_dial?: AccuracyDial;
  thousand?: Thousand;
  pricing?: Pricing;
  date: string;
  n_test: number;
  tau: number;
  accept: number;
  headline: string;
  strategies: Record<string, StrategySummary>;
  significance: {
    mcnemar: { p_value: number; a_only_correct: number; b_only_correct: number };
    cost_saving: { saving_pct: number; ci95: [number, number] };
    p95_latency: { reduction_pct: number; ci95: [number, number] };
  };
  calibration: { ece: number; bins: { confidence: number; accuracy: number; n: number }[] };
  route_mix: Record<string, number>;
  sweep: (StrategySummary & { tau: number })[];
  split?: string;
  /** Corrections published after the run, shown under the headline. */
  notes?: string[];
  breakdown?: {
    without_current: {
      n: number;
      strategies: Record<string, { accuracy: number; avg_cost_usd: number }>;
      mcnemar: { p_value: number };
      cost_saving: { saving_pct: number; ci95: [number, number] };
    };
    checks?: {
      n: number;
      fixed_by_checks: number;
      broken_by_checks: number;
      escalated: number;
      extra_cost_pct: number;
    };
    web_search?: {
      usd_per_search: number;
      free_per_month: number;
      strategies: Record<string, { n: number; questions: number; avg_cost_usd: number }>;
    };
  };
}

export interface AppConfig {
  modes: string[];
  profiles?: string[];
  levels?: Record<string, number>;
  default_level?: string;
  tau: number;
  accept: number;
  router: string;
  calibrated: boolean;
  models: Record<string, { id: string; provider: string }>;
}

/** POST /v1/feedback: the verdict was stored; a wrong answer may have left the cache. */
export interface FeedbackResult {
  trace_id: string;
  correct: boolean;
  evicted: boolean;
  router_label: boolean;
}
