import { REPO_URL, Wordmark } from "./Navbar";

const LINKS = [
  { href: REPO_URL, label: "Repository" },
  { href: `${REPO_URL}/blob/main/docs/architecture.md`, label: "Architecture" },
  { href: `${REPO_URL}/blob/main/docs/results.md`, label: "Benchmark notes" },
  { href: `${REPO_URL}/blob/main/docs/design-decisions.md`, label: "Design decisions" },
] as const;

const CITATION = `NeuroRoute: cost-aware routing with confidence-gated escalation.
${REPO_URL}`;

export default function Footer() {
  return (
    <footer className="border-t border-ink">
      <div className="mx-auto grid max-w-6xl gap-8 px-6 py-10 md:grid-cols-[1fr_1.2fr]">
        <div className="space-y-3">
          <Wordmark />
          <nav aria-label="Project links" className="flex flex-wrap gap-x-5 gap-y-2 text-sm text-ink-2">
            {LINKS.map((l) => (
              <a key={l.label} href={l.href} target="_blank" rel="noreferrer" className="hover:text-ink hover:underline underline-offset-4">
                {l.label}
              </a>
            ))}
          </nav>
        </div>
        <div>
          <p className="eyebrow">Cite this project</p>
          <pre className="mt-2 whitespace-pre-wrap border border-rule bg-surface px-4 py-3 font-mono text-xs leading-relaxed text-ink-2">
            {CITATION}
          </pre>
        </div>
      </div>
    </footer>
  );
}
