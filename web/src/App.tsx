import { useEffect, useState } from "react";
import Benchmark from "./pages/Benchmark";
import MetricsPage from "./pages/Metrics";
import Playground from "./pages/Playground";
import Traces from "./pages/Traces";

const PAGES = {
  playground: { label: "Playground", el: <Playground /> },
  traces: { label: "Traces", el: <Traces /> },
  metrics: { label: "Metrics", el: <MetricsPage /> },
  benchmark: { label: "Benchmark", el: <Benchmark /> },
} as const;
type Page = keyof typeof PAGES;

const REPO = "https://github.com/VedMungra/Neuroroute";

function currentPage(): Page {
  const h = window.location.hash.replace("#/", "").split("/")[0] as Page;
  return h in PAGES ? h : "playground";
}

export default function App() {
  const [page, setPage] = useState<Page>(currentPage());
  useEffect(() => {
    const on = () => setPage(currentPage());
    window.addEventListener("hashchange", on);
    return () => window.removeEventListener("hashchange", on);
  }, []);
  useEffect(() => {
    document.title = `${PAGES[page].label} · NeuroRoute`;
  }, [page]);

  return (
    <div className="flex min-h-screen flex-col">
      <a
        href="#main"
        className="sr-only rounded bg-slate-50 px-3 py-2 text-sm focus:not-sr-only focus:absolute focus:left-2 focus:top-2 focus:z-20"
      >
        Skip to content
      </a>
      <header className="sticky top-0 z-10 border-b border-slate-200 bg-[#0e0f11]">
        <div className="mx-auto flex max-w-6xl items-center gap-3 px-3 py-2.5 sm:gap-6 sm:px-4 sm:py-3">
          <a href="#/playground" className="flex shrink-0 items-center gap-2 font-bold tracking-tight" aria-label="NeuroRoute home">
            <span className="grid h-8 w-8 place-items-center rounded-lg bg-blue-600 text-sm text-white">
              <svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true">
                <circle cx="5" cy="12" r="2" />
                <circle cx="19" cy="6" r="2" />
                <circle cx="19" cy="18" r="2" />
                <path d="M7 12h4l6-6M11 12l6 6" />
              </svg>
            </span>
            <span className="hidden sm:inline">
              NeuroRoute
            </span>
          </a>
          <nav className="-mx-1 flex min-w-0 gap-0.5 overflow-x-auto px-1 text-sm sm:gap-1" aria-label="Pages">
            {(Object.keys(PAGES) as Page[]).map((p) => (
              <a
                key={p}
                href={`#/${p}`}
                aria-current={p === page ? "page" : undefined}
                className={`shrink-0 rounded-md px-2.5 py-1.5 font-medium sm:px-3 ${
                  p === page ? "bg-slate-200 text-slate-950" : "text-slate-600 hover:bg-slate-100 hover:text-slate-900"
                }`}
              >
                {PAGES[p].label}
              </a>
            ))}
          </nav>
          <span className="ml-auto hidden items-center gap-2 text-xs text-slate-500 lg:flex">
            <span className="h-1.5 w-1.5 rounded-full bg-emerald-500" aria-hidden="true" />
            cheapest path that is still likely to be right
          </span>
        </div>
      </header>
      <main id="main" className="mx-auto w-full max-w-6xl flex-1 px-3 py-5 sm:px-4 sm:py-6">
        {PAGES[page].el}
      </main>
      <footer className="border-t border-slate-200">
        <div className="mx-auto flex max-w-6xl flex-wrap items-center gap-x-4 gap-y-1 px-3 py-3 text-xs text-slate-500 sm:px-4">
          <span>NeuroRoute · cost-aware routing for SNH'26 (SNH-AI-02)</span>
          <a className="hover:text-slate-800 hover:underline" href={REPO} target="_blank" rel="noreferrer">
            Source on GitHub
          </a>
          <a className="hover:text-slate-800 hover:underline" href={`${REPO}/blob/main/docs/architecture.md`} target="_blank" rel="noreferrer">
            How it works
          </a>
          <a className="hover:text-slate-800 hover:underline" href={`${REPO}/blob/main/docs/results.md`} target="_blank" rel="noreferrer">
            Full results
          </a>
        </div>
      </footer>
    </div>
  );
}
