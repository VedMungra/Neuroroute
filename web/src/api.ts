import type { Answer, AppConfig, Benchmark, FeedbackResult, Metrics, TraceSummary } from "./types";

const BASE = import.meta.env.VITE_API_BASE ?? "";

async function req<T>(path: string, init?: RequestInit): Promise<T> {
  const r = await fetch(BASE + path, init);
  if (!r.ok) {
    let msg = `${r.status} ${r.statusText}`;
    try {
      const body = await r.json();
      if (body?.detail) msg = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
    } catch {
      /* not JSON */
    }
    throw new ApiError(msg, r.status);
  }
  return r.json() as Promise<T>;
}

export class ApiError extends Error {
  constructor(message: string, public status: number) {
    super(message);
  }
}

export const api = {
  feedback: (traceId: string, correct: boolean) =>
    req<FeedbackResult>("/v1/feedback", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ trace_id: traceId, correct }),
    }),
  answer: (query: string, mode: string, profile = "fast", accuracy?: string) =>
    req<Answer>("/v1/answer", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query, mode, profile, ...(accuracy ? { accuracy } : {}) }),
    }),
  answerAudio: (audio: Blob, mode: string, query?: string, profile = "fast", accuracy?: string) => {
    const fd = new FormData();
    fd.append("audio", audio, "question.webm");
    fd.append("mode", mode);
    fd.append("profile", profile);
    if (accuracy) fd.append("accuracy", accuracy);
    if (query) fd.append("query", query);
    return req<Answer>("/v1/answer", { method: "POST", body: fd });
  },
  answerPdf: (pdf: File, query: string) => {
    const fd = new FormData();
    fd.append("pdf", pdf, pdf.name || "document.pdf");
    fd.append("mode", "auto");
    if (query.trim()) fd.append("query", query.trim());
    return req<Answer>("/v1/answer", { method: "POST", body: fd });
  },
  answerImage: (image: Blob, query: string, mode: string) => {
    const fd = new FormData();
    fd.append("image", image, image instanceof File ? image.name : "image");
    fd.append("mode", mode);
    if (query.trim()) fd.append("query", query.trim());
    return req<Answer>("/v1/answer", { method: "POST", body: fd });
  },
  transcribe: (audio: Blob) => {
    const fd = new FormData();
    fd.append("audio", audio, "question.webm");
    return req<{ text: string }>("/v1/transcribe", { method: "POST", body: fd });
  },
  clearMyTraces: () => req<{ deleted: number }>("/v1/traces", { method: "DELETE" }),
  clearMyCache: () => req<{ questions: number; cleared: number }>("/v1/cache/clear", { method: "POST" }),
  traces: (limit = 50) => req<TraceSummary[]>(`/v1/traces?limit=${limit}`),
  trace: (id: string) => req<TraceSummary>(`/v1/traces/${id}`),
  metrics: () => req<Metrics>("/v1/metrics"),
  benchmark: () => req<Benchmark>("/v1/benchmark"),
  config: () => req<AppConfig>("/v1/config"),
};

export const usd = (x: number | undefined | null, digits = 5) =>
  x == null ? "–" : `$${x.toFixed(digits)}`;
export const inr = (x: number | undefined | null) => (x == null ? "–" : `₹${(x * 95).toFixed(3)}`);
export const ms = (x: number | undefined | null) =>
  x == null ? "–" : x >= 1000 ? `${(x / 1000).toFixed(2)} s` : `${Math.round(x)} ms`;
export const pct = (x: number | undefined | null, digits = 0) =>
  x == null ? "–" : `${(100 * x).toFixed(digits)}%`;
