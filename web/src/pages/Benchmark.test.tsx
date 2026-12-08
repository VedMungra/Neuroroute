import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
// The real files the API serves at /v1/benchmark: the page must render what the backend writes.
import results from "../../../docs/results.json";
import live from "../../../docs/live-router.json";
import dial from "../../../docs/accuracy-dial.json";
import pricing from "../../../docs/pricing.json";
import thousand from "../../../docs/thousand.json";
import { json, stubFetch } from "../test/setup";
import BenchmarkPage from "./Benchmark";

const served = { ...results, live_router: live, accuracy_dial: dial, pricing, thousand };

describe("Benchmark page", () => {
  it("shows the 1,000-question test as it came out, including where it costs more", async () => {
    stubFetch({ "/v1/benchmark": () => json(served) });
    render(<BenchmarkPage />);
    const card = await screen.findByTestId("thousand");
    const a = thousand.all;
    expect(card.textContent).toContain(`${a.cost_saving.saving_pct.toFixed(0)}% lower model cost, accuracy a tie`);
    expect(card.textContent).toContain(`${(100 * a.accuracy).toFixed(1)}% vs ${(100 * a.fixed_accuracy).toFixed(1)}%`);
    const dear = thousand.by_route.large_rag.cost_saving.saving_pct;
    expect(card.textContent).toContain(`${(-dear).toFixed(0)}% higher`);
    expect(card.textContent).toContain("Large model + documents");
  });

  it("shows no earlier test beside it", async () => {
    stubFetch({ "/v1/benchmark": () => json(served) });
    render(<BenchmarkPage />);
    await screen.findByTestId("thousand");
    expect(document.body.textContent).not.toMatch(/359|358|router v1/i);
  });

  it("prices a month of questions and re-prices them with a pricier large model", async () => {
    stubFetch({ "/v1/benchmark": () => json(served) });
    render(<BenchmarkPage />);
    const card = await screen.findByTestId("savings");
    const saved = (thousand.all.fixed_cost_usd - thousand.all.cost_usd) * 1_000_000;
    expect(screen.getByTestId("saved").textContent).toContain(`$${Math.round(saved).toLocaleString("en-US")}`);
    fireEvent.click(screen.getByRole("button", { name: "10M" }));
    expect(screen.getByTestId("saved").textContent).toContain(`$${Math.round(saved * 10).toLocaleString("en-US")}`);
    expect(card.textContent).toContain("Web search is extra");
    fireEvent.click(screen.getByRole("button", { name: "20× the price" }));
    const x20 = pricing.curve.find((c) => c.large_price_x === 20)!;
    expect(screen.getByTestId("pricier").textContent).toContain(`${(100 * x20.saving).toFixed(0)}%`);
  });

  it("says so when there is no result yet", async () => {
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
