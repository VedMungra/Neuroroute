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

  return (
    <div className="min-h-screen">
      <header className="sticky top-0 z-10 border-b border-slate-200 bg-white/90 backdrop-blur">
        <div className="mx-auto flex max-w-6xl items-center gap-6 px-4 py-3">
          <a href="#/playground" className="flex items-center gap-2 font-bold tracking-tight">
            <span className="grid h-7 w-7 place-items-center rounded-lg bg-blue-600 text-sm text-white">N</span>
            NeuroRoute
          </a>
          <nav className="flex gap-1 text-sm">
            {(Object.keys(PAGES) as Page[]).map((p) => (
              <a
                key={p}
                href={`#/${p}`}
                className={`rounded-md px-3 py-1.5 font-medium ${
                  p === page ? "bg-slate-900 text-white" : "text-slate-600 hover:bg-slate-100"
                }`}
              >
                {PAGES[p].label}
              </a>
            ))}
          </nav>
          <span className="ml-auto hidden text-xs text-slate-500 sm:block">
            cheapest path that is still likely to be right
          </span>
        </div>
      </header>
      <main className="mx-auto max-w-6xl px-4 py-6">{PAGES[page].el}</main>
    </div>
  );
}
