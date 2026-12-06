const LINKS = [
  { href: "#simulator", label: "Simulator" },
  { href: "#architecture", label: "Architecture" },
  { href: "#benchmarks", label: "Benchmarks" },
  { href: "#tradeoffs", label: "Trade-offs" },
] as const;

export const REPO_URL = "https://github.com/VedMungra/Neuroroute";

export function Wordmark() {
  return (
    <span className="flex items-center gap-2.5 font-semibold tracking-tight">
      <svg width="20" height="20" viewBox="0 0 20 20" aria-hidden="true">
        <rect x="0.75" y="0.75" width="18.5" height="18.5" fill="none" stroke="currentColor" strokeWidth="1.5" />
        <path d="M4.5 10h4.5l5.5-4.5M9 10l5.5 4.5" fill="none" stroke="currentColor" strokeWidth="1.5" />
        <rect x="13.2" y="13.2" width="3" height="3" fill="#c85a17" />
      </svg>
      NeuroRoute
    </span>
  );
}

export default function Navbar() {
  return (
    <header className="sticky top-0 z-40 border-b border-ink bg-paper/95 backdrop-blur-[2px]">
      <div className="mx-auto flex h-14 max-w-6xl items-center gap-6 px-6">
        <a href="#top" aria-label="NeuroRoute, back to top">
          <Wordmark />
        </a>
        <nav aria-label="Sections" className="ml-auto hidden items-center gap-6 text-sm md:flex">
          {LINKS.map((l) => (
            <a key={l.href} href={l.href} className="text-ink-2 hover:text-ink hover:underline underline-offset-4">
              {l.label}
            </a>
          ))}
          <a
            href={REPO_URL}
            className="border border-ink px-3 py-1 font-mono text-xs hover:bg-ink hover:text-paper"
            rel="noreferrer"
            target="_blank"
          >
            GitHub
          </a>
        </nav>
        <a href={REPO_URL} className="ml-auto font-mono text-xs underline md:hidden" rel="noreferrer" target="_blank">
          GitHub
        </a>
      </div>
    </header>
  );
}
