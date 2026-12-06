import ArchitectureComparison from "@/components/ArchitectureComparison";
import BenchmarkBreakdown from "@/components/BenchmarkBreakdown";
import EngineeringTradeoffs from "@/components/EngineeringTradeoffs";
import Footer from "@/components/Footer";
import Hero from "@/components/Hero";
import Navbar from "@/components/Navbar";
import RoutingSimulator from "@/components/RoutingSimulator";

function Section({
  id,
  index,
  title,
  lede,
  children,
}: {
  id: string;
  index: string;
  title: string;
  lede: string;
  children: React.ReactNode;
}) {
  return (
    <section id={id} aria-labelledby={`${id}-title`} className="border-b border-rule">
      <div className="mx-auto max-w-6xl px-6 py-16 md:py-20">
        <div className="mb-10 grid gap-4 md:grid-cols-[13rem_1fr] md:gap-8">
          <p className="eyebrow pt-1.5">{index}</p>
          <div>
            <h2 id={`${id}-title`} className="text-3xl font-semibold leading-tight tracking-[-0.02em]">
              {title}
            </h2>
            <p className="mt-3 max-w-[44em] text-ink-2">{lede}</p>
          </div>
        </div>
        {children}
      </div>
    </section>
  );
}

export default function Home() {
  return (
    <>
      <Navbar />
      <main id="main">
        <Hero />
        <Section
          id="simulator"
          index="01 / Path inspector"
          title="Try a query"
          lede="Pick a sample or type your own question, then follow the route: the router's estimate, the cheapest path that clears the bar, the confidence check, and either an early exit or an escalation."
        >
          <RoutingSimulator />
        </Section>
        <Section
          id="architecture"
          index="02 / Architecture"
          title="Fixed pipeline versus learned routing"
          lede="Both have the same five primitives. The difference is who decides which ones run for a given question, and when to stop."
        >
          <ArchitectureComparison />
        </Section>
        <Section
          id="benchmarks"
          index="03 / Benchmarks"
          title="Measured against the fixed pipeline"
          lede="The two headline numbers, how they were measured, and where they come from."
        >
          <BenchmarkBreakdown />
        </Section>
        <Section
          id="tradeoffs"
          index="04 / Trade-offs"
          title="Engineering notes"
          lede="Where routing pays off, where it is fragile, and what keeps the worst case bounded."
        >
          <EngineeringTradeoffs />
        </Section>
      </main>
      <Footer />
    </>
  );
}
