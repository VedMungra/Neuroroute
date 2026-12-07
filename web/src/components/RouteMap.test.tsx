import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import type { Answer } from "../types";
import RouteMap, { pathOf } from "./RouteMap";

const base = {
  trace_id: "t1",
  query: "q",
  answer: "a",
  mode: "auto",
  route: "small",
  final_route: "small",
  confidence: 0.9,
  low_confidence: false,
  escalations: 0,
  cost_usd: 0.00005,
  latency_ms: 550,
  reason: "",
  cached: false,
  fallback: false,
  used_large: false,
  sources: [],
  steps: [],
} as unknown as Answer;

const step = (kind: string, name: string) => ({ kind, name, rung: 1, cost_usd: 0, latency_ms: 0, tokens_in: 0, tokens_out: 0, detail: {} });

describe("route map labels", () => {
  it("names the live router and the cache lifetimes", () => {
    render(<RouteMap res={null} busy={false} profile="fast" />);
    expect(screen.getByText("Router v3")).toBeTruthy();
    expect(screen.getByText("Redis · 24 h, web 1 h")).toBeTruthy();
    expect(screen.getByText("documents + web")).toBeTruthy();
  });

  it("shows the tools rung 2 actually used", () => {
    const math = { ...base, route: "small_math", escalations: 2, steps: [step("escalate", "large_math"), step("escalate", "top_math")] };
    render(<RouteMap res={math as unknown as Answer} busy={false} profile="fast" />);
    expect(screen.getAllByText("calculator")).toHaveLength(2); // the small+calc route and rung 2
    expect(screen.queryByText("documents + web")).toBeNull();
  });
});

describe("route map path", () => {
  it("follows router, route, model and check for an auto answer", () => {
    expect(pathOf(base)).toEqual(["input", "router", "small", "m20", "check", "answer"]);
    expect(pathOf({ ...base, route: "large_rag" })).toEqual(["input", "router", "large_rag", "m120", "check", "answer"]);
  });

  it("adds each escalation rung that ran", () => {
    const res = { ...base, route: "small_rag", escalations: 2, steps: [step("escalate", "large_rag"), step("escalate", "top_rag_web")] };
    expect(pathOf(res as unknown as Answer)).toEqual(["input", "router", "small_rag", "m20", "check", "rung1", "rung2", "answer"]);
    const large = { ...base, route: "large", escalations: 1, steps: [step("escalate", "top_rag_web")] };
    expect(pathOf(large as unknown as Answer)).toEqual(["input", "router", "large", "m120", "check", "rung2", "answer"]);
  });

  it("short-cuts cache hits and images, and skips the router for forced routes", () => {
    expect(pathOf({ ...base, cached: true })).toEqual(["input", "cache", "answer"]);
    expect(pathOf({ ...base, route: "vision", final_route: "vision" })).toEqual(["input", "vision", "answer"]);
    expect(pathOf({ ...base, mode: "fixed", route: "large_rag" })).toEqual(["input", "large_rag", "m120", "answer"]);
  });
});

describe("RouteMap", () => {
  it("lights the answer's path, shows its host, cost and time, and invites a question when idle", () => {
    const { rerender, container } = render(<RouteMap res={null} busy={false} profile="fast" />);
    expect(screen.getByText("Ask a question to watch its path light up.")).toBeTruthy();
    expect(container.querySelectorAll("[data-lit]").length).toBe(0);

    rerender(<RouteMap res={{ ...base, profile: "economy" }} busy={false} profile="fast" />);
    expect(container.querySelectorAll("[data-lit]").length).toBe(6);
    expect(screen.getAllByText("DeepInfra · economy").length).toBe(2); // both open-weight models' host
    expect(screen.getByText("$0.000050 · 550 ms")).toBeTruthy();
    expect(screen.getByText("confidence 90%")).toBeTruthy();
    expect(container.querySelectorAll(".route-seg").length).toBe(5);
  });

  it("pulses the router while answering", () => {
    const { container } = render(<RouteMap res={null} busy profile="fast" />);
    expect(screen.getByText(/the router is scoring every path/)).toBeTruthy();
    expect(container.querySelector(".route-pulse")).toBeTruthy();
  });
});
