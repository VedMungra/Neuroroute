import { cleanup } from "@testing-library/react";
import { afterEach, vi } from "vitest";

// Recharts measures its container; jsdom has no layout, so give it a no-op observer.
class ResizeObserverStub {
  observe() {}
  unobserve() {}
  disconnect() {}
}
globalThis.ResizeObserver ??= ResizeObserverStub as unknown as typeof ResizeObserver;

// jsdom has no object URLs; image previews only need a string back.
URL.createObjectURL ??= () => "blob:test-image";
URL.revokeObjectURL ??= () => {};

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

/** A fetch stub answering by path; anything unexpected fails the test loudly. */
export function stubFetch(routes: Record<string, () => Response | Promise<Response>>) {
  const f = vi.fn(async (url: string, _init?: RequestInit) => {
    const path = url.split("?")[0];
    const h = routes[path];
    if (!h) throw new Error(`unexpected fetch ${url}`);
    return h();
  });
  vi.stubGlobal("fetch", f);
  return f;
}

export const json = (body: unknown, status = 200, statusText = "") =>
  new Response(JSON.stringify(body), {
    status,
    statusText,
    headers: { "content-type": "application/json" },
  });
