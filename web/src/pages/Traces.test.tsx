import { fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { json, stubFetch } from "../test/setup";
import Traces from "./Traces";

const base = {
  input_kind: "text",
  mode: "auto",
  low_confidence: false,
  escalations: 0,
  reason: "cheapest route with p ≥ τ (0.90 ≥ 0.80)",
  cached: false,
  fallback: false,
  used_large: false,
  status: "ok",
  baseline_cost_usd: 0.0004,
  sources: [],
};

const ROWS = [
  {
    ...base,
    id: "t-1",
    created_at: new Date().toISOString(),
    query: "What is the capital of Australia?",
    answer: "Canberra",
    route: "small",
    final_route: "small",
    confidence: 0.93,
    cost_usd: 0.000047,
    latency_ms: 578,
  },
  {
    ...base,
    id: "t-2",
    created_at: new Date().toISOString(),
    query: "Who won the most recent F1 title?",
    answer: "",
    route: null,
    final_route: null,
    confidence: null,
    cost_usd: 0,
    latency_ms: 12,
    status: "error",
    low_confidence: true,
  },
];

const DETAIL = {
  ...ROWS[0],
  steps: [
    {
      kind: "route",
      name: "decision",
      model: null,
      provider: null,
      rung: 0,
      tokens_in: 0,
      tokens_out: 0,
      cost_usd: 0,
      latency_ms: 0,
      detail: { reason: "cheapest route with p ≥ τ (0.90 ≥ 0.80)", complexity: "easy", plan: ["small", "large"] },
    },
  ],
};

afterEach(() => {
  window.location.hash = "";
});

describe("Traces", () => {
  it("lists requests with plain route names, flags failures, and filters", async () => {
    stubFetch({ "/v1/traces": () => json(ROWS) });
    render(<Traces />);
    expect(await screen.findByText("What is the capital of Australia?")).toBeTruthy();
    expect(screen.getByText("Small model")).toBeTruthy();
    expect(screen.getByText("93%")).toBeTruthy();
    expect(screen.getByText("failed")).toBeTruthy();
    expect(screen.getByText("2 of 2")).toBeTruthy();

    fireEvent.change(screen.getByLabelText("Filter traces by question"), { target: { value: "australia" } });
    expect(screen.getByText("1 of 2")).toBeTruthy();
    expect(screen.queryByText("Who won the most recent F1 title?")).toBeNull();
  });

  it("opens a trace from the URL with its facts, complexity and a way back", async () => {
    window.location.hash = "#/traces/t-1";
    stubFetch({ "/v1/traces": () => json(ROWS), "/v1/traces/t-1": () => json(DETAIL) });
    render(<Traces />);
    expect(await screen.findByText("Canberra")).toBeTruthy();
    expect(screen.getByText("complexity: easy")).toBeTruthy();
    expect(screen.getByText("← All traces").getAttribute("href")).toBe("#/traces");
    expect(screen.getByText("Every step it took")).toBeTruthy();
  });

  it("clears this browser's cached answers and reloads the list", async () => {
    window.location.hash = "#/traces";
    const f = stubFetch({
      "/v1/traces": () => json(ROWS),
      "/v1/cache/clear": () => json({ questions: 2, cleared: 2 }),
    });
    render(<Traces />);
    await screen.findByText("What is the capital of Australia?");
    const before = f.mock.calls.filter(([u]) => String(u).startsWith("/v1/traces")).length;
    fireEvent.click(screen.getByRole("button", { name: "Clear my cache & reload" }));
    expect((await screen.findByTestId("cache-cleared")).textContent).toContain("Cleared 2 cached answers");
    const clear = f.mock.calls.find(([u]) => u === "/v1/cache/clear");
    expect(clear?.[1]?.method).toBe("POST");
    expect(f.mock.calls.filter(([u]) => String(u).startsWith("/v1/traces")).length).toBeGreaterThan(before);
  });

  it("deletes this browser's traces after a confirmation", async () => {
    window.location.hash = "#/traces";
    let rows = ROWS;
    const f = stubFetch({
      "/v1/traces": () => (f.mock.calls.some(([u, i]) => u === "/v1/traces" && i?.method === "DELETE") ? json([]) : json(rows)),
    });
    vi.stubGlobal("confirm", () => true);
    render(<Traces />);
    await screen.findByText("What is the capital of Australia?");
    rows = [];
    fireEvent.click(screen.getByRole("button", { name: "Clear my traces" }));
    expect((await screen.findByTestId("cache-cleared")).textContent).toContain("Deleted");
    expect(f.mock.calls.some(([u, i]) => u === "/v1/traces" && i?.method === "DELETE")).toBe(true);
    expect(await screen.findByText("0 of 0")).toBeTruthy();
  });
});
