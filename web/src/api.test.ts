import { describe, expect, it } from "vitest";
import { ApiError, api, inr, ms, pct, usd } from "./api";
import { json, stubFetch } from "./test/setup";

describe("formatters", () => {
  it("formats money, time and percentages, and dashes for missing values", () => {
    expect(usd(0.000242, 6)).toBe("$0.000242");
    expect(inr(0.01)).toBe("₹0.950");
    expect(ms(950)).toBe("950 ms");
    expect(ms(1675)).toBe("1.68 s");
    expect(pct(0.848, 1)).toBe("84.8%");
    for (const f of [usd, inr, ms, pct]) {
      expect(f(null)).toBe("–");
      expect(f(undefined)).toBe("–");
    }
  });
});

describe("api client", () => {
  it("posts the question as JSON to /v1/answer", async () => {
    const f = stubFetch({ "/v1/answer": () => json({ answer: "Canberra" }) });
    const res = await api.answer("Capital of Australia?", "auto");
    expect(res.answer).toBe("Canberra");
    const [url, init] = f.mock.calls[0];
    expect(url).toBe("/v1/answer");
    expect(init?.method).toBe("POST");
    expect(JSON.parse(String(init?.body))).toEqual({ query: "Capital of Australia?", mode: "auto", profile: "fast" });
  });

  it("sends audio as multipart form data", async () => {
    const f = stubFetch({ "/v1/answer": () => json({ answer: "ok" }) });
    await api.answerAudio(new Blob(["x"], { type: "audio/webm" }), "auto");
    const body = f.mock.calls[0][1]?.body as FormData;
    expect(body).toBeInstanceOf(FormData);
    expect(body.get("mode")).toBe("auto");
    expect(body.get("profile")).toBe("fast");
    expect(body.get("audio")).toBeInstanceOf(Blob);
    expect(body.get("query")).toBeNull();
  });

  it("surfaces the API's own error message and status, e.g. the daily budget", async () => {
    const detail = "this demo's daily budget ($0.50) is used up; it resets at 00:00 UTC.";
    stubFetch({ "/v1/answer": () => json({ detail }, 429, "Too Many Requests") });
    const e = await api.answer("q", "auto").catch((x) => x);
    expect(e).toBeInstanceOf(ApiError);
    expect(e.status).toBe(429);
    expect(e.message).toBe(detail);
  });

  it("shows validation errors from FastAPI, which arrive as a list", async () => {
    stubFetch({ "/v1/answer": () => json({ detail: [{ msg: "query is blank" }] }, 422) });
    const e = await api.answer(" ", "auto").catch((x) => x);
    expect(e.status).toBe(422);
    expect(e.message).toContain("query is blank");
  });

  it("falls back to the status line when the body is not JSON", async () => {
    stubFetch({
      "/v1/metrics": () => new Response("<html>bad gateway</html>", { status: 502, statusText: "Bad Gateway" }),
    });
    const e = await api.metrics().catch((x) => x);
    expect(e.message).toBe("502 Bad Gateway");
  });
});
