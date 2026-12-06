# NeuroRoute project page

Next.js (App Router) + TypeScript + Tailwind CSS v4. No UI or charting libraries: the
simulator, tabs and charts are plain React, SVG and Tailwind.

```powershell
cd site
npm install
npm run dev        # http://localhost:3000
npm run build      # production build (static)
npm run start      # serve the build
```

| Path | What it is |
| --- | --- |
| `src/app/layout.tsx` | Fonts (Inter, JetBrains Mono via `next/font`), metadata, skip link |
| `src/app/globals.css` | Tailwind v4 `@theme` tokens: paper, ink, hairlines, signal amber, confident green |
| `src/app/page.tsx` | Assembles the sections |
| `src/data/routingScenarios.ts` | Typed primitives, thresholds, the five scenarios, the benchmark figures |
| `src/components/RoutingSimulator.tsx` | Client island: sample tabs, custom query, step-by-step route, cost and latency |
| `src/components/ArchitectureComparison.tsx` | Client island: fixed pipeline vs learned router, tab per primitive |
| `src/components/BenchmarkBreakdown.tsx` | SVG charts and methodology notes |
| `src/components/EngineeringTradeoffs.tsx` | Calibration, router overhead, tail-latency bounds |
| `src/components/Navbar.tsx`, `Hero.tsx`, `Footer.tsx` | Page chrome |

Measured numbers (thresholds, benchmark) come from the running system and `docs/results.md`.
The simulator's confidence scores, cost units and latencies are illustrative and labelled so.
