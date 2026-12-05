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
  vision: "Claude Haiku (vision)",
};

export const routeName = (id: string | null | undefined) => (id ? (ROUTES[id] ?? id) : "–");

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
  vision: "Claude Haiku reading the image",
};

/** A route as it reads inside a sentence: "the small model with web search". */
export const routePhrase = (id: string | null | undefined) => (id ? (PHRASES[id] ?? id) : "no route");

export const MODE_LABELS: Record<string, string> = {
  auto: "Auto: NeuroRoute chooses (recommended)",
  fixed: "Baseline: always large model + documents",
};

export const MODE_HELP: Record<string, string> = {
  auto: "The router picks the cheapest route likely to be right, checks the answer and escalates only if needed.",
  fixed: "What most apps do: every question goes to the large model with document search. Use it to compare cost.",
};

export const modeLabel = (m: string) => MODE_LABELS[m] ?? routeName(m);
export const modeHelp = (m: string) =>
  MODE_HELP[m] ?? `Always uses ${routeName(m).toLowerCase()}, with no confidence check. Useful for comparing routes.`;

export const COMPLEXITY_STYLE: Record<string, string> = {
  easy: "bg-emerald-100 text-emerald-800",
  moderate: "bg-sky-100 text-sky-800",
  "high-risk": "bg-amber-100 text-amber-900",
  vision: "bg-violet-100 text-violet-800",
};

export const COMPLEXITY_HELP: Record<string, string> = {
  easy: "The small model alone is predicted to get this right",
  moderate: "Needs documents, web search or the large model, and the router is confident about which",
  "high-risk": "The router is unsure, so the answer gets the full confidence check",
  vision: "An image is attached, so vision processing is required: a model that reads images answers",
};

export const IMAGE_TYPES = ["image/png", "image/jpeg", "image/webp", "image/gif"];
export const MAX_IMAGE_BYTES = 5 * 1024 * 1024;

/** Serving profiles: the same routing on different hosts for the small and large models. */
const PROFILE_LABELS: Record<string, string> = {
  fast: "Fast (Groq)",
  economy: "Economy (DeepInfra)",
};
const PROFILE_HELP: Record<string, string> = {
  fast: "Quickest replies. The default.",
  economy: "The same models on a cheaper host: about 80% less per question, but 3 to 7 times slower.",
};
export const profileLabel = (p: string) => PROFILE_LABELS[p] ?? p;
export const profileHelp = (p: string) => PROFILE_HELP[p] ?? "";
