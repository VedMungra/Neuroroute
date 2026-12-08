/** Plain-English names for the ids the API uses. The ids stay visible where they help
 * (timeline, tooltips), but people read these first. */

const ROUTES: Record<string, string> = {
  small: "Small model",
  small_math: "Small model + calculator",
  small_rag: "Small model + documents",
  small_web: "Small model + web search",
  large: "Large model",
  large_rag: "Large model + documents",
  large_math: "Large model + calculator",
  large_web: "Large model + web search",
  top_rag_web: "Claude Haiku + documents + web",
  top_rag: "Claude Haiku + documents",
  top_math: "Claude Haiku + calculator",
  small_pdf: "Small model + your PDF",
  large_pdf: "Large model + your PDF",
  top_pdf: "Claude Haiku + your PDF",
  vision: "Claude Haiku (vision)",
};

export const routeName = (id: string | null | undefined) => (id ? (ROUTES[id] ?? id) : "–");

const SHORT: Record<string, string> = {
  small: "small",
  small_math: "small + calc",
  small_rag: "small + docs",
  small_web: "small + web",
  large: "large",
  large_rag: "large + docs",
};

/** A route in a few characters, for chips: "small + web". */
export const routeShort = (id: string) => SHORT[id] ?? id;

/** The accuracy dial. Numbers: router only, 358 held-out questions (experiments/accuracy_dial). */
export const LEVEL_LABELS: Record<string, string> = {
  cheapest: "Cheapest",
  balanced: "Balanced",
  careful: "Careful",
};

export const LEVEL_HELP: Record<string, string> = {
  cheapest: "Bar 0.60: 84.4% right on held-out questions (fixed pipeline 84.9%) at 72% lower model cost.",
  balanced: "Bar 0.80 (default): 88.5% right on held-out questions at 48% lower model cost.",
  careful: "Bar 0.90: 88.8% right on held-out questions at 37% lower model cost; little gain over Balanced.",
};

export const levelLabel = (l: string) => LEVEL_LABELS[l] ?? l;
export const levelHelp = (l: string) => LEVEL_HELP[l] ?? "";

/** Routes cheapest first, then the escalation rungs. */
export const routeOrder = (id: string) => {
  const i = Object.keys(ROUTES).indexOf(id);
  return i < 0 ? 99 : i;
};

const PHRASES: Record<string, string> = {
  small: "the small model",
  small_math: "the small model with a calculator",
  small_rag: "the small model with document search",
  small_web: "the small model with web search",
  large: "the large model",
  large_rag: "the large model with document search",
  large_math: "the large model with a calculator",
  large_web: "the large model with web search",
  top_rag_web: "Claude Haiku with documents and web search",
  top_rag: "Claude Haiku with document search",
  top_math: "Claude Haiku with a calculator",
  small_pdf: "the small model reading your PDF",
  large_pdf: "the large model reading your PDF",
  top_pdf: "Claude Haiku reading your PDF",
  vision: "Claude Haiku reading the image",
};

/** A route as it reads inside a sentence: "the small model with web search". */
export const routePhrase = (id: string | null | undefined) => (id ? (PHRASES[id] ?? id) : "no route");

export const MODE_LABELS: Record<string, string> = {
  auto: "Auto: NeuroRoute chooses (recommended)",
  fixed: "Baseline: always large model + documents",
};

export const MODE_HELP: Record<string, string> = {
  auto: "Cheapest route likely to be right; escalates if unsure.",
  fixed: "Always the large model with documents, for comparison.",
};

export const modeLabel = (m: string) => MODE_LABELS[m] ?? routeName(m);
export const modeHelp = (m: string) =>
  MODE_HELP[m] ?? `Always ${routeName(m).toLowerCase()}, no checks.`;

export const COMPLEXITY_STYLE: Record<string, string> = {
  easy: "bg-emerald-100 text-emerald-800",
  moderate: "bg-sky-100 text-sky-800",
  "high-risk": "bg-amber-100 text-amber-900",
  vision: "bg-violet-100 text-violet-800",
};

export const COMPLEXITY_HELP: Record<string, string> = {
  easy: "Small model alone should get it right",
  moderate: "Needs documents, web search or the large model",
  "high-risk": "Router unsure: full confidence check",
  vision: "Image: read by a vision model",
};

export const IMAGE_TYPES = ["image/png", "image/jpeg", "image/webp", "image/gif"];
export const MAX_IMAGE_BYTES = 5 * 1024 * 1024;

/** Serving profiles: the same routing on different hosts for the small and large models. */
const PROFILE_LABELS: Record<string, string> = {
  fast: "Fast (Groq)",
  economy: "Economy (DeepInfra)",
};
const PROFILE_HELP: Record<string, string> = {
  fast: "Fastest. Default.",
  economy: "About 80% cheaper, 3–7× slower.",
};
export const profileLabel = (p: string) => PROFILE_LABELS[p] ?? p;
export const profileHelp = (p: string) => PROFILE_HELP[p] ?? "";
