import { useEffect, useState } from "react";
import { Benchmarks } from "./pages/Benchmarks";
import { Explorer } from "./pages/Explorer";
import { Playground } from "./pages/Playground";
import { Rag } from "./pages/Rag";
import { Card, cx } from "./ui";

const ROUTES = [["overview", "Overview"], ["playground", "Search playground"], ["explorer", "Index explorer"], ["rag", "RAG assistant"], ["benchmarks", "Benchmarks"], ["api", "API"]] as const;
type Route = (typeof ROUTES)[number][0];
const current = (): Route => {
  const h = window.location.hash.replace("#/", "") as Route;
  return ROUTES.some(([r]) => r === h) ? h : "overview";
};

const ENDPOINTS: [string, string, string][] = [
  ["POST", "/api/search", "{query | vector, k, metric, algorithm, ef} → ranked items + index latency"],
  ["POST", "/api/compare", "Same query on all three indexes, recall vs brute force"],
  ["GET", "/api/items", "Demo collection with PCA coordinates"],
  ["POST / DELETE", "/api/items[/{id}]", "Insert (keyword-encoded or raw 16-D vector) / delete; capped"],
  ["POST", "/api/demo/reset", "Restore the 20 built-in items"],
  ["GET", "/api/index/hnsw?metric=", "Layer statistics and real graph edges"],
  ["GET", "/api/index/kdtree", "Top split structure"],
  ["GET", "/api/benchmarks", "Results of the last benchmark run"],
  ["GET / POST / DELETE", "/api/documents", "List / embed & add / remove documents (Ollama)"],
  ["POST", "/api/retrieve", "Top passages for a question"],
  ["POST", "/api/ask", "Citation-checked answer + sources; refuses without relevant passages"],
  ["GET", "/api/status", "Ollama availability, models, collection sizes"],
];

function Overview({ go }: { go: (r: Route) => void }) {
  return (
    <div className="space-y-6">
      <section className="max-w-3xl">
        <p className="font-mono text-xs uppercase tracking-[0.14em] text-blue">Vector search from first principles</p>
        <h1 className="mt-2 text-3xl font-semibold tracking-tight sm:text-4xl">Three nearest-neighbour indexes, built from scratch and measured</h1>
        <p className="mt-4 text-[1.02rem] leading-relaxed text-ink-2">OWN-AI implements brute-force, KD-tree and HNSW search in Python and NumPy — no FAISS, hnswlib or scikit-learn — with cosine, euclidean and manhattan distance, a reproducible benchmark, an index explorer, and a retrieval-augmented question-answering pipeline on local Ollama models.</p>
        <div className="mt-6 flex flex-wrap gap-3">
          <button type="button" onClick={() => go("playground")} className="rounded-md bg-blue px-4 py-2 text-sm font-semibold text-white hover:bg-blue-700">Open the playground</button>
          <button type="button" onClick={() => go("benchmarks")} className="rounded-md border border-line-strong bg-surface px-4 py-2 text-sm font-medium hover:border-ink-2">See the benchmarks</button>
        </div>
      </section>
      <div className="grid gap-5 md:grid-cols-3">
        <Card title="Brute force"><p className="text-sm text-ink-2">Exact. One vectorised distance computation over every vector. The ground truth the other two are measured against.</p></Card>
        <Card title="KD-tree"><p className="text-sm text-ink-2">Exact. Median splits on the widest dimension, leaf buckets, branch-and-bound pruning. Fast in low dimensions, degrades as dimension grows.</p></Card>
        <Card title="HNSW"><p className="text-sm text-ink-2">Approximate. A layered proximity graph with the paper’s neighbour-selection heuristic; ef trades recall for latency.</p></Card>
      </div>
      <Card title="Project history">
        <p className="text-sm leading-relaxed text-ink-2">OWN-AI was first written in C++ (preserved in <code className="font-mono">legacy/cpp</code>). In November 2026 the engine, API and RAG pipeline were reimplemented in Python with AI pair-programming assistance. Porting surfaced three defects in the original — an invalid KD-tree pruning bound for cosine, a single cosine HNSW graph reused for every metric, and a neighbour-selection rule that fragmented the HNSW graph on clustered data — all fixed and covered by tests.</p>
      </Card>
    </div>
  );
}

export default function App() {
  const [route, setRoute] = useState<Route>(current);
  useEffect(() => {
    const f = () => { setRoute(current()); window.scrollTo(0, 0); };
    window.addEventListener("hashchange", f);
    return () => window.removeEventListener("hashchange", f);
  }, []);
  useEffect(() => { document.title = `${ROUTES.find(([r]) => r === route)?.[1]} · OWN-AI`; }, [route]);
  const go = (r: Route) => { window.location.hash = `#/${r}`; };

  return (
    <div className="min-h-dvh">
      <a href="#main" className="sr-only focus:not-sr-only focus:fixed focus:left-3 focus:top-3 focus:z-50 focus:rounded focus:bg-blue focus:px-3 focus:py-1.5 focus:text-white">Skip to content</a>
      <header className="sticky top-0 z-40 border-b border-line bg-surface/90 backdrop-blur">
        <div className="mx-auto flex max-w-[1200px] flex-wrap items-center gap-x-6 gap-y-2 px-4 py-3 sm:px-6">
          <a href="#/overview" className="flex items-center gap-2"><img src="/favicon.svg" alt="" className="h-7 w-7" /><span className="text-sm font-semibold">OWN-AI</span></a>
          <nav aria-label="Primary" className="flex flex-1 gap-1 overflow-x-auto">
            {ROUTES.map(([r, l]) => <a key={r} href={`#/${r}`} aria-current={route === r ? "page" : undefined} className={cx("whitespace-nowrap rounded-md px-2.5 py-1.5 text-sm", route === r ? "bg-subtle font-medium text-ink" : "text-muted hover:text-ink")}>{l}</a>)}
          </nav>
          <a href="https://github.com/parasar0810/OWN-AI" target="_blank" rel="noreferrer" className="text-sm text-muted hover:text-ink">GitHub ↗</a>
        </div>
      </header>
      <main id="main" className="mx-auto max-w-[1200px] px-4 py-8 sm:px-6">
        {route === "overview" && <Overview go={go} />}
        {route === "playground" && <Playground />}
        {route === "explorer" && <Explorer />}
        {route === "rag" && <Rag />}
        {route === "benchmarks" && <Benchmarks />}
        {route === "api" && (
          <div className="space-y-5">
            <header><p className="font-mono text-xs uppercase tracking-[0.14em] text-blue">API</p><h1 className="mt-1 text-2xl font-semibold tracking-tight">HTTP API</h1>
              <p className="mt-1 text-sm text-muted">Interactive OpenAPI docs at <a className="text-blue underline" href="/api/docs">/api/docs</a>. Errors: <code className="font-mono">{`{"error": {"code", "message"}}`}</code>; 422 invalid input, 404 not found, 409 limit reached, 429 rate limited, 503 Ollama unavailable.</p></header>
            <Card><div className="overflow-x-auto"><table className="w-full min-w-[640px] text-left text-sm"><tbody>{ENDPOINTS.map(([m, p, d]) => <tr key={p} className="border-t border-line first:border-0 align-top"><td className="py-2 pr-3 font-mono text-xs text-blue">{m}</td><td className="py-2 pr-4 font-mono text-xs">{p}</td><td className="py-2 text-ink-2">{d}</td></tr>)}</tbody></table></div></Card>
          </div>
        )}
      </main>
      <footer className="border-t border-line"><div className="mx-auto max-w-[1200px] px-4 py-5 text-xs text-muted sm:px-6">OWN-AI · Priyanshu Parasar · Python engine (2026) · original C++ in legacy/cpp</div></footer>
    </div>
  );
}
