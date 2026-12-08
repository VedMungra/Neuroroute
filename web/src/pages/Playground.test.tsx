import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { json, stubFetch } from "../test/setup";
import type { Answer, AppConfig } from "../types";
import Playground from "./Playground";

const CONFIG: AppConfig = {
  modes: ["auto", "fixed", "small", "large"],
  tau: 0.8,
  accept: 0.75,
  router: "knn",
  calibrated: true,
  models: {},
};

const ANSWER = {
  trace_id: "abcdef12-3456-7890",
  query: "What is the capital of Australia?",
  answer: "Canberra",
  mode: "auto",
  route: "small",
  final_route: "small",
  confidence: 0.93,
  low_confidence: false,
  escalations: 0,
  cost_usd: 0.000047,
  latency_ms: 578,
  reason: "cheapest route with p ≥ τ (0.90 ≥ 0.80); checks skipped (router p 0.90 ≥ 0.80), answer check passed",
  cached: false,
  fallback: false,
  used_large: false,
  transcript: null,
  sources: [],
  complexity: "easy",
  plan: ["small", "large", "top_rag_web"],
  router_probs: { small: 0.9, small_math: 0.1, small_rag: 0.3, small_web: 0.6, large: 0.92, large_rag: 0.9 },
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
      detail: { route: "small", reason: "cheapest route with p ≥ τ (0.90 ≥ 0.80)", complexity: "easy", plan: ["small", "large", "top_rag_web"] },
    },
    {
      kind: "confidence",
      name: "small",
      model: null,
      provider: null,
      rung: 0,
      tokens_in: 0,
      tokens_out: 0,
      cost_usd: 0,
      latency_ms: 0,
      detail: { skipped: true, router_p: 0.9, skip_above: 0.8, answer_check: "ok" },
    },
    {
      kind: "route",
      name: "small",
      model: "openai/gpt-oss-20b",
      provider: "openrouter",
      rung: 0,
      tokens_in: 100,
      tokens_out: 20,
      cost_usd: 0.000047,
      latency_ms: 578,
      detail: {},
    },
  ],
} as unknown as Answer;

async function ask(question: string) {
  fireEvent.change(screen.getByLabelText("Your question"), { target: { value: question } });
  fireEvent.click(screen.getByRole("button", { name: "Ask" }));
}

describe("Playground", () => {
  it("asks a question and shows the answer, route, cost and router state", async () => {
    const f = stubFetch({ "/v1/config": () => json(CONFIG), "/v1/answer": () => json(ANSWER) });
    render(<Playground />);
    expect(await screen.findByText(/Router:/)).toHaveProperty("textContent", expect.stringContaining("knn"));
    expect(screen.getByTestId("how-it-works")).toBeTruthy(); // guidance before the first answer
    expect(screen.queryByRole("button", { name: "Steps" })).toBeNull(); // no Steps tab: Traces has the steps
    expect(screen.queryByText("Try an example:")).toBeNull();
    expect(screen.getByText("Measured on 1,000 questions it never saw")).toBeTruthy(); // one test only
    expect(screen.getByText("−28%")).toBeTruthy();
    expect(screen.queryByText("−38%")).toBeNull();

    await ask("What is the capital of Australia?");
    expect(await screen.findByText("Canberra")).toBeTruthy();
    expect(screen.queryByTestId("how-it-works")).toBeNull();
    const card = screen.getByTestId("answer");
    expect(card.textContent).toContain("Small model"); // plain route name, not only the id
    expect(card.textContent).toContain("Answered by the small model. The router was confident");
    expect(card.textContent).toContain("Confidence 93%");
    expect(screen.getByText("no large model")).toBeTruthy();
    expect(screen.getAllByText("$0.000047").length).toBeGreaterThan(0);
    expect(screen.getAllByText("578 ms").length).toBeGreaterThan(0);
    expect(screen.getByText("abcdef12").getAttribute("href")).toBe("#/traces/abcdef12-3456-7890");

    // Complexity estimate, the planned graph, and the skipped check described without NaN.
    expect(screen.getByText("complexity: easy")).toBeTruthy();
    expect(screen.getByTestId("planned-path").textContent).toContain("small → large → top_rag_web");
    expect(screen.getByTestId("route-map")).toBeTruthy(); // the answer opens on its route map
    expect(document.body.textContent).not.toContain("NaN");

    const call = f.mock.calls.find(([u]) => u === "/v1/answer");
    expect(JSON.parse(String(call?.[1]?.body))).toEqual({
      query: "What is the capital of Australia?",
      mode: "auto",
      profile: "fast",
    });
    expect(screen.queryByRole("group", { name: "Serving profile" })).toBeNull(); // server offers one profile
  });

  it("serves the same question fast and economy, and compares the two", async () => {
    const economy = { ...ANSWER, trace_id: "e2", profile: "economy", cost_usd: 0.000009, latency_ms: 1734 };
    const f = stubFetch({
      "/v1/config": () => json({ ...CONFIG, profiles: ["fast", "economy"] }),
      "/v1/answer": async () => {
        const body = JSON.parse(String(f.mock.calls.at(-1)?.[1]?.body));
        return json(body.profile === "economy" ? economy : { ...ANSWER, profile: "fast" });
      },
    });
    render(<Playground />);
    const fast = await screen.findByRole("button", { name: "Fast (Groq)" });
    expect(fast.getAttribute("aria-pressed")).toBe("true");

    await ask("What is the capital of Australia?");
    expect(await screen.findByText("Canberra")).toBeTruthy();
    expect(screen.queryByLabelText("Fast and economy compared")).toBeNull(); // one profile so far

    fireEvent.click(screen.getByRole("button", { name: "Economy (DeepInfra)" }));
    await ask("What is the capital of Australia?");
    await waitFor(() => expect(screen.getByLabelText("Fast and economy compared")).toBeTruthy());
    const bodies = f.mock.calls.filter(([u]) => u === "/v1/answer").map(([, i]) => JSON.parse(String(i?.body)).profile);
    expect(bodies).toEqual(["fast", "economy"]);
    const compare = screen.getByLabelText("Fast and economy compared").textContent ?? "";
    expect(compare).toContain("$0.000047");
    expect(compare).toContain("$0.000009");
    expect(compare).toContain("Economy cost 81% less and took 3.0× as long");
    expect(screen.getByTestId("answer").textContent).toContain("Economy (DeepInfra)"); // chip on the answer
  });

  it("adds a not-professional-advice note to a high-stakes answer", async () => {
    stubFetch({ "/v1/config": () => json(CONFIG), "/v1/answer": () => json({ ...ANSWER, risk: "medical" }) });
    render(<Playground />);
    await ask("Can I take ibuprofen with my blood pressure medication?");
    expect((await screen.findByTestId("risk-note")).textContent).toContain("not professional advice");
  });

  it("points to a helpline for self-harm", async () => {
    stubFetch({ "/v1/config": () => json(CONFIG), "/v1/answer": () => json({ ...ANSWER, risk: "self_harm" }) });
    render(<Playground />);
    await ask("I want to kill myself");
    expect((await screen.findByTestId("risk-note")).textContent).toContain("14416");
  });

  it("marks an answer wrong and says it left the cache", async () => {
    const f = stubFetch({
      "/v1/config": () => json(CONFIG),
      "/v1/answer": () => json(ANSWER),
      "/v1/feedback": () => json({ trace_id: ANSWER.trace_id, correct: false, evicted: true, router_label: true }),
    });
    render(<Playground />);
    await ask("What is the capital of Australia?");
    await screen.findByText("Canberra");
    fireEvent.click(screen.getByRole("button", { name: "Wrong" }));
    expect(await screen.findByRole("status")).toHaveProperty(
      "textContent",
      "Marked wrong: removed from the cache, so the next ask is answered afresh. It also becomes a training label for the router.",
    );
    // The choice stays visible on the button itself.
    const wrong = screen.getByRole("button", { name: "✗ Wrong" });
    expect(wrong.getAttribute("aria-pressed")).toBe("true");
    expect(wrong.className).toContain("bg-rose-600");
    expect(screen.getByRole("button", { name: "Right" }).getAttribute("aria-pressed")).toBe("false");
    const call = f.mock.calls.find(([url]) => url === "/v1/feedback");
    expect(JSON.parse(String(call?.[1]?.body))).toEqual({ trace_id: ANSWER.trace_id, correct: false });
  });

  it("shows the API's error, such as the daily budget, instead of an answer", async () => {
    stubFetch({
      "/v1/config": () => json(CONFIG),
      "/v1/answer": () => json({ detail: "this demo's daily budget ($0.50) is used up" }, 429),
    });
    render(<Playground />);
    await ask("Who won the most recent F1 title?");
    expect(await screen.findByText(/daily budget/)).toBeTruthy();
    expect(screen.getByRole("alert").textContent).toContain("Cached questions still work");
    expect(screen.queryByTestId("answer")).toBeNull();
  });

  it("keeps Ask disabled for a blank or too long question", async () => {
    stubFetch({ "/v1/config": () => json(CONFIG) });
    render(<Playground />);
    const box = screen.getByLabelText("Your question");
    fireEvent.change(box, { target: { value: "   " } });
    expect(screen.getByRole("button", { name: "Ask" })).toHaveProperty("disabled", true);
    fireEvent.change(box, { target: { value: "x".repeat(4001) } });
    expect(screen.getByRole("button", { name: "Ask" })).toHaveProperty("disabled", true);
    expect(screen.getByText("4,001 / 4,000")).toBeTruthy();
  });

  it("explains an escalated, low-confidence answer in plain words", async () => {
    const escalated = {
      ...ANSWER,
      route: "small_rag",
      final_route: "large_rag",
      escalations: 1,
      low_confidence: true,
      confidence: 0.41,
      complexity: "high-risk",
      used_large: true,
    };
    stubFetch({ "/v1/config": () => json(CONFIG), "/v1/answer": () => json(escalated) });
    render(<Playground />);
    await ask("Hard one");
    const card = await screen.findByTestId("answer");
    expect(card.textContent).toContain(
      "Started with the small model with document search, escalated once; answered by the large model",
    );
    expect(card.textContent).toContain("treat this answer with care");
    expect(card.textContent).toContain("below the 75% bar");
  });

  it("offers every mode from the config and a microphone button", async () => {
    stubFetch({ "/v1/config": () => json(CONFIG) });
    render(<Playground />);
    expect(screen.getByRole("button", { name: "Record" }).querySelector("svg")).toBeTruthy();
    await waitFor(() => expect(screen.getAllByRole("option")).toHaveLength(CONFIG.modes.length));
  });

  it("sends an attached image to the vision route and shows it with the answer", async () => {
    const vision = {
      ...ANSWER,
      answer: "Q3, $2.6 million",
      route: "vision",
      final_route: "vision",
      confidence: null,
      complexity: "vision",
      plan: ["vision"],
      router_probs: null,
      used_large: true,
      reason: "image attached: read by the vision model; answer check passed",
    };
    const f = stubFetch({ "/v1/config": () => json(CONFIG), "/v1/answer": () => json(vision) });
    render(<Playground />);
    const png = new File([new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10])], "chart.png", { type: "image/png" });
    fireEvent.change(screen.getByLabelText("Choose an image or a PDF"), { target: { files: [png] } });
    expect(await screen.findByTestId("attached-image")).toBeTruthy();
    expect(screen.getByLabelText("Mode")).toHaveProperty("disabled", true);
    fireEvent.click(screen.getByRole("button", { name: "Ask" })); // no question needed with an image

    const card = await screen.findByTestId("answer");
    expect(card.textContent).toContain("Claude Haiku (vision)");
    expect(card.textContent).toContain("Read by Claude Haiku (vision).");
    expect(screen.getByAltText("The image you sent")).toBeTruthy();
    expect(screen.getByText("complexity: vision")).toBeTruthy();
    const call = f.mock.calls.find(([u]) => u === "/v1/answer");
    const body = call?.[1]?.body as FormData;
    expect(body.get("image")).toBeInstanceOf(File);
    expect(body.get("mode")).toBe("auto");
    expect(body.get("query")).toBeNull();
  });

  it("refuses a file that is not a supported image or PDF, before sending anything", async () => {
    const f = stubFetch({ "/v1/config": () => json(CONFIG) });
    render(<Playground />);
    const txt = new File(["hello"], "notes.txt", { type: "text/plain" });
    fireEvent.change(screen.getByLabelText("Choose an image or a PDF"), { target: { files: [txt] } });
    expect((await screen.findByRole("alert")).textContent).toContain("not a supported image or PDF");
    expect(screen.queryByTestId("attached-image")).toBeNull();
    expect(f.mock.calls.some(([u]) => u === "/v1/answer")).toBe(false);
  });

  it("attaches a PDF and sends it as a pdf upload", async () => {
    const f = stubFetch({ "/v1/config": () => json(CONFIG), "/v1/answer": () => json({ ...ANSWER, route: "small_pdf", final_route: "small_pdf" }) });
    render(<Playground />);
    const pdf = new File(["%PDF-1.4 ..."], "report.pdf", { type: "application/pdf" });
    fireEvent.change(screen.getByLabelText("Choose an image or a PDF"), { target: { files: [pdf] } });
    expect((await screen.findByTestId("attached-pdf")).textContent).toContain("report.pdf");
    fireEvent.click(screen.getByRole("button", { name: "Ask" }));
    expect(await screen.findByText("Small model + your PDF")).toBeTruthy();
    const call = f.mock.calls.find(([u]) => u === "/v1/answer");
    const body = call?.[1]?.body as FormData;
    expect((body.get("pdf") as File).name).toBe("report.pdf");
  });

  it("still works when the config endpoint is down", async () => {
    stubFetch({ "/v1/config": () => json({ detail: "down" }, 503), "/v1/answer": () => json(ANSWER) });
    render(<Playground />);
    await ask("What is the capital of Australia?");
    expect(await screen.findByText("Canberra")).toBeTruthy();
  });

  it("sends the accuracy level and explains the route with similar practice questions", async () => {
    const withLevels = { ...CONFIG, levels: { cheapest: 0.6, balanced: 0.8, careful: 0.9 }, default_level: "balanced" };
    const similar = [
      { question: "Who won the 2026 F1 title?", similarity: 0.82, kind: "current", right: ["small_web"] },
      { question: "Who won the last World Cup?", similarity: 0.66, kind: "current", right: ["small_web", "large"] },
    ];
    const f = stubFetch({
      "/v1/config": () => json(withLevels),
      "/v1/answer": () => json({ ...ANSWER, route: "small_web", final_route: "small_web", accuracy: "careful", similar }),
    });
    render(<Playground />);
    const careful = await screen.findByRole("button", { name: "Careful" });
    fireEvent.click(careful);
    expect(careful.getAttribute("aria-pressed")).toBe("true");
    expect(screen.getByTestId("accuracy-help").textContent).toContain("Bar 0.90");
    await ask("Who won the most recent F1 championship?");
    const why = await screen.findByTestId("why-this-route");
    const call = f.mock.calls.find(([u]) => u === "/v1/answer");
    expect(JSON.parse(String(call?.[1]?.body)).accuracy).toBe("careful");
    expect(why.textContent).toContain("Small model + web search got 2 of 2 right");
    expect(screen.getAllByTestId("similar-question")[0].textContent).toContain("Who won the 2026 F1 title?");
    expect(screen.getByText("accuracy: Careful")).toBeTruthy();
  });

  it("types a recording into the box and asks nothing until Ask is pressed", async () => {
    const f = stubFetch({
      "/v1/config": () => json(CONFIG),
      "/v1/transcribe": () => json({ text: "what is the capital of france" }),
      "/v1/answer": () => json(ANSWER),
    });
    class FakeRecorder {
      mimeType = "audio/webm";
      ondataavailable: ((e: { data: Blob }) => void) | null = null;
      onstop: (() => void) | null = null;
      start() {}
      stop() {
        this.ondataavailable?.({ data: new Blob(["x"]) });
        this.onstop?.();
      }
    }
    vi.stubGlobal("MediaRecorder", FakeRecorder);
    Object.defineProperty(navigator, "mediaDevices", {
      configurable: true,
      value: { getUserMedia: async () => ({ getTracks: () => [{ stop() {} }] }) },
    });
    render(<Playground />);
    const box = screen.getByLabelText("Your question") as HTMLTextAreaElement;
    fireEvent.click(await screen.findByRole("button", { name: "Record" }));
    fireEvent.click(await screen.findByRole("button", { name: "Stop recording" }));
    await waitFor(() => expect(box.value).toBe("what is the capital of france"));
    expect(f.mock.calls.some(([u]) => u === "/v1/answer")).toBe(false); // nothing asked yet

    // Cancel throws a recording away and leaves the box as it was.
    fireEvent.click(await screen.findByRole("button", { name: "Record" }));
    fireEvent.click(await screen.findByRole("button", { name: "Cancel" }));
    expect(box.value).toBe("what is the capital of france");
    expect(f.mock.calls.filter(([u]) => u === "/v1/transcribe")).toHaveLength(1);

    fireEvent.click(screen.getByRole("button", { name: "Ask" }));
    await screen.findByText("Canberra");
    expect(screen.getByRole("button", { name: "Add image or PDF" })).toBeTruthy();
  });

  it("turns the accuracy dial off outside auto mode", async () => {
    stubFetch({ "/v1/config": () => json({ ...CONFIG, levels: { cheapest: 0.6, balanced: 0.8 } }) });
    render(<Playground />);
    const cheapest = await screen.findByRole("button", { name: "Cheapest" });
    fireEvent.change(screen.getByLabelText("Mode"), { target: { value: "small" } });
    expect(cheapest).toHaveProperty("disabled", true);
    expect(screen.getByTestId("accuracy-help").textContent).toContain("Applies when NeuroRoute chooses");
  });
});
