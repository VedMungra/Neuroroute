import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
// The real file the API serves at /v1/benchmark: the page must render what the backend writes.
import results from "../../../docs/results.json";
import live from "../../../docs/live-router.json";
import { json, stubFetch } from "../test/setup";
import BenchmarkPage from "./Benchmark";

describe("Benchmark page", () => {
  it("renders the saved results: split, headline, table and both breakdowns", async () => {
    stubFetch({ "/v1/benchmark": () => json(results) });
    render(<BenchmarkPage />);
    expect(await screen.findByText(results.headline)).toBeTruthy();
    expect(screen.getByText(/Held-out fresh test split/)).toBeTruthy();

    const nr = results.strategies.neuroroute;
    const row = screen.getByText("NeuroRoute").closest("tr");
    expect(row?.textContent).toContain(`${(100 * nr.accuracy).toFixed(1)}%`);
    expect(row?.textContent).toContain(`$${nr.avg_cost_usd.toFixed(6)}`);

    expect(screen.getByTestId("without-current").textContent).toContain(
      `${results.breakdown.without_current.n} questions`,
    );
    expect(screen.getByTestId("checks").textContent).toContain(
      `${results.breakdown.checks.escalated} escalated`,
    );
    const ws = results.breakdown.web_search;
    const fees = screen.getByTestId("web-search-fees").textContent;
    expect(fees).toContain(`${ws.strategies.neuroroute.questions} of ${ws.strategies.neuroroute.n} questions`);
    expect(fees).toContain("$0.001862");
    const notes = screen.getAllByTestId("benchmark-note").map((n) => n.textContent ?? "");
    expect(notes.some((n) => n.includes("Scorer correction"))).toBe(true);
    expect(notes.some((n) => n.includes("Router v2"))).toBe(true);
    expect(notes.some((n) => n.includes("Router v3"))).toBe(true);
  });

  it("puts the live router's held-out result first, from the file the API serves", async () => {
    stubFetch({ "/v1/benchmark": () => json({ ...results, live_router: live }) });
    render(<BenchmarkPage />);
    const card = await screen.findByTestId("live-router");
    const a = live.all;
    expect(card.textContent).toContain(`${a.n} held-out questions`);
    expect(card.textContent).toContain(`${(100 * a.accuracy).toFixed(1)}% accurate vs ${(100 * a.fixed_accuracy).toFixed(1)}%`);
    expect(card.textContent).toContain(`${a.cost_saving.saving_pct.toFixed(0)}% lower model cost`);
    expect(card.textContent).toContain("Easy everyday questions");
    expect(screen.getByText(/First benchmark: router v1/)).toBeTruthy();
  });

  it("explains how to create results when there are none yet", async () => {
    stubFetch({ "/v1/benchmark": () => json({ detail: "no benchmark yet" }, 404) });
    render(<BenchmarkPage />);
    expect(await screen.findByText(/No benchmark yet/)).toBeTruthy();
  });

  it("shows other API errors as they are", async () => {
    stubFetch({ "/v1/benchmark": () => json({ detail: "database down" }, 503) });
    render(<BenchmarkPage />);
    expect(await screen.findByText("database down")).toBeTruthy();
  });
});
