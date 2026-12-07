import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { json, stubFetch } from "../test/setup";
import MetricsPage from "./Metrics";

// The five live questions of 7 December: one web search ($0.008) used to make the page say
// "Cost saved -101.4%" against an estimate that never searches.
const FIVE = {
  requests: 5,
  answered: 5,
  errors: 0,
  error_rate: 0,
  cost_usd: 0.008941,
  search_fees_usd: 0.008,
  searches: 1,
  compared: 4,
  model_cost_usd: 0.000873,
  baseline_cost_usd: 0.00152,
  cost_saved_usd: 0.000647,
  cost_saved_pct: 42.6,
  avg_cost_usd: 0.001788,
  p50_ms: 1434,
  p95_ms: 12166,
  max_ms: 12166,
  escalation_rate: 0,
  large_avoided_rate: 0.6,
  cache_hit_rate: 0,
  low_confidence_rate: 0,
  route_mix: { small: 0.2, small_rag: 0.2, small_web: 0.2, large_rag: 0.2, vision: 0.2 },
  fallbacks_by_provider: {},
};

describe("Metrics", () => {
  it("compares model cost and shows the web search fee apart", async () => {
    stubFetch({ "/v1/metrics": () => json(FIVE) });
    render(<MetricsPage />);
    expect(await screen.findByText("42.6%")).toBeTruthy();
    expect(screen.getByText("Model cost saved")).toBeTruthy();
    expect(screen.getByText(/\$0\.00065 less than the fixed pipeline on 4 routed questions/)).toBeTruthy();
    expect(screen.getByText(/\$0\.0080 on 1 web search/)).toBeTruthy();
  });

  it("calls the slowest of a few answers what it is, not a p95", async () => {
    stubFetch({ "/v1/metrics": () => json(FIVE) });
    render(<MetricsPage />);
    expect(await screen.findByText("Slowest time")).toBeTruthy();
    expect(screen.getByText("slowest of 5 answers; a p95 needs 20+")).toBeTruthy();
    expect(screen.queryByText("Slow-case time")).toBeNull();
  });

  it("says more, not a negative less, when routing cost more", async () => {
    stubFetch({ "/v1/metrics": () => json({ ...FIVE, cost_saved_usd: -0.0002, cost_saved_pct: -13.2 }) });
    render(<MetricsPage />);
    expect(await screen.findByText("-13.2%")).toBeTruthy();
    expect(screen.getByText(/\$0\.00020 more than the fixed pipeline/)).toBeTruthy();
  });

  it("claims no saving when nothing was routed", async () => {
    stubFetch({ "/v1/metrics": () => json({ ...FIVE, compared: 0, cost_saved_usd: null, cost_saved_pct: null }) });
    render(<MetricsPage />);
    expect(await screen.findByText("no routed text questions yet")).toBeTruthy();
  });
});
