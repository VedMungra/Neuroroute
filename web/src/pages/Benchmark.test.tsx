import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
// The real file the API serves at /v1/benchmark: the page must render what the backend writes.
import results from "../../../docs/results.json";
import live from "../../../docs/live-router.json";
import dial from "../../../docs/accuracy-dial.json";
import pricing from "../../../docs/pricing.json";
import thousand from "../../../docs/thousand.json";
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
    expect(screen.getByText(/Earlier benchmark: router v1/)).toBeTruthy();
    expect(screen.getByTestId("first-benchmark").hasAttribute("open")).toBe(false); // folded away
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

  it("prices a month of questions and re-prices them with a pricier large model", async () => {
    stubFetch({ "/v1/benchmark": () => json({ ...results, live_router: live, pricing }) });
    render(<BenchmarkPage />);
    const card = await screen.findByTestId("savings");
    const saved = (live.all.fixed_cost_usd - live.all.cost_usd) * 1_000_000;
    expect(screen.getByTestId("saved").textContent).toContain(`$${Math.round(saved).toLocaleString("en-US")}`);
    fireEvent.click(screen.getByRole("button", { name: "10M" }));
    expect(screen.getByTestId("saved").textContent).toContain(`$${Math.round(saved * 10).toLocaleString("en-US")}`);
    expect(card.textContent).toContain("Web search is extra");
    fireEvent.click(screen.getByRole("button", { name: "20× the price" }));
    const x20 = pricing.curve.find((c) => c.large_price_x === 20)!;
    expect(screen.getByTestId("pricier").textContent).toContain(`${(100 * x20.saving).toFixed(0)}%`);
  });

  it("shows the accuracy dial's measured curve with the three named levels", async () => {
    stubFetch({ "/v1/benchmark": () => json({ ...results, accuracy_dial: dial }) });
    render(<BenchmarkPage />);
    const card = await screen.findByTestId("accuracy-dial");
    for (const name of ["Cheapest", "Balanced", "Careful"]) expect(card.textContent).toContain(name);
    const cheapest = dial.curve.find((c) => c.tau === 0.6)!;
    expect(card.textContent).toContain(`${(100 * cheapest.accuracy).toFixed(1)}%`);
  });

  it("shows the 1,000-question test as it came out, including where it costs more", async () => {
    stubFetch({ "/v1/benchmark": () => json({ ...results, thousand }) });
    render(<BenchmarkPage />);
    const card = await screen.findByTestId("thousand");
    const a = thousand.all;
    expect(card.textContent).toContain(`${a.cost_saving.saving_pct.toFixed(0)}% lower model cost, accuracy a tie`);
    expect(card.textContent).toContain(`${(100 * a.accuracy).toFixed(1)}% vs ${(100 * a.fixed_accuracy).toFixed(1)}%`);
    const dear = thousand.by_route.large_rag.cost_saving.saving_pct;
    expect(card.textContent).toContain(`${(-dear).toFixed(0)}% higher`);
    expect(card.textContent).toContain("Large model + documents");
  });
});
