import { useCallback, useEffect, useState } from "react";
import { ALGOS, METRICS, api, type Algo, type CompareRes, type Item, type Metric, type SearchRes } from "../api";
import { Btn, CAT_COLOR, CAT_LABEL, Card, Err, Pill, Scatter, Seg } from "../ui";

const EXAMPLES = ["binary tree search", "sushi and ramen", "probability theorem", "tennis tournament", "graph algorithms"];

export function Playground() {
  const [items, setItems] = useState<Item[]>([]);
  const [q, setQ] = useState("binary tree search");
  const [algo, setAlgo] = useState<Algo>("hnsw");
  const [metric, setMetric] = useState<Metric>("cosine");
  const [k, setK] = useState(5);
  const [res, setRes] = useState<SearchRes | null>(null);
  const [cmp, setCmp] = useState<CompareRes | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [newText, setNewText] = useState("");

  const load = useCallback(() => api.items().then(setItems).catch((e) => setError(e.message)), []);
  useEffect(() => { void load(); }, [load]);

  const run = async (query = q) => {
    if (!query.trim()) return;
    setBusy(true); setError(null);
    try {
      const [r, c] = await Promise.all([api.search(query, k, metric, algo), api.compare(query, k, metric)]);
      setRes(r); setCmp(c);
    } catch (e) { setError((e as Error).message); } finally { setBusy(false); }
  };

  const add = async () => {
    if (!newText.trim()) return;
    try { await api.addItem(newText); setNewText(""); await load(); } catch (e) { setError((e as Error).message); }
  };

  return (
    <div className="space-y-5">
      <header>
        <p className="font-mono text-xs uppercase tracking-[0.14em] text-blue">Vector search playground</p>
        <h1 className="mt-1 text-2xl font-semibold tracking-tight">Query one collection with three index structures</h1>
        <p className="mt-1 max-w-3xl text-sm text-muted">20 hand-built 16-dimensional vectors in four topics. Text is turned into a vector by a deterministic <strong className="text-ink-2">keyword demo encoder</strong> — a toy that makes index behaviour visible, not a learned embedding. Real embeddings are used in the RAG assistant.</p>
      </header>

      <Card>
        <form onSubmit={(e) => { e.preventDefault(); void run(); }} className="space-y-3">
          <div className="flex flex-wrap gap-2">
            <label className="sr-only" htmlFor="q">Query</label>
            <input id="q" value={q} onChange={(e) => setQ(e.target.value)} maxLength={500} placeholder="e.g. binary tree search"
              className="min-w-0 flex-1 rounded-md border border-line-strong px-3 py-2 text-sm outline-none focus:border-blue" />
            <Btn primary type="submit" disabled={busy || !q.trim()}>{busy ? "Searching…" : "Search"}</Btn>
          </div>
          <div className="flex flex-wrap items-center gap-x-5 gap-y-3 text-sm">
            <Seg label="Algorithm" value={algo} onChange={setAlgo} options={ALGOS.map((a) => ({ id: a.id, label: a.label }))} />
            <Seg label="Metric" value={metric} onChange={setMetric} options={METRICS.map((m) => ({ id: m, label: m }))} />
            <label className="flex items-center gap-2 text-muted">top-k
              <input type="number" min={1} max={20} value={k} onChange={(e) => setK(Math.min(20, Math.max(1, Number(e.target.value) || 1)))} className="w-16 rounded-md border border-line-strong px-2 py-1 text-ink" />
            </label>
          </div>
          <div className="flex flex-wrap gap-1.5">
            {EXAMPLES.map((x) => <button key={x} type="button" onClick={() => { setQ(x); void run(x); }} className="rounded-full border border-line px-2.5 py-0.5 text-xs text-muted hover:border-blue hover:text-blue">{x}</button>)}
          </div>
        </form>
      </Card>

      {error && <Err>{error}</Err>}

      <div className="grid gap-5 lg:grid-cols-[minmax(0,1.1fr)_minmax(0,1fr)]">
        <Card title="Results" sub={res ? `${ALGOS.find((a) => a.id === res.algorithm)?.label} · ${res.metric} · index query ${res.latency_ms.toFixed(3)} ms` : "Run a query"}>
          {!res && <p className="text-sm text-muted">Nothing yet.</p>}
          {res && (
            <ol className="divide-y divide-line">
              {res.results.map((r, i) => (
                <li key={r.id} className="flex items-start gap-3 py-2.5">
                  <span className="mt-0.5 w-5 font-mono text-xs text-muted">{i + 1}</span>
                  <span className="mt-1.5 h-2.5 w-2.5 shrink-0 rounded-full" style={{ background: CAT_COLOR[r.category] ?? CAT_COLOR.custom }} aria-hidden="true" />
                  <span className="min-w-0 flex-1 text-sm text-ink">{r.text} <span className="text-xs text-muted">· {CAT_LABEL[r.category] ?? r.category}</span></span>
                  <span className="font-mono text-xs tabular-nums text-ink-2">{r.distance?.toFixed(4)}</span>
                </li>
              ))}
            </ol>
          )}
          {res?.keyword_scores && (
            <p className="mt-3 border-t border-line pt-3 font-mono text-[0.72rem] text-muted">
              encoder scores: {Object.entries(res.keyword_scores).map(([c, s]) => `${c} ${s.toFixed(2)}`).join(" · ")}
            </p>
          )}
        </Card>

        <Card title="Embedding space" sub="2-D PCA of the actual 16-D vectors · results outlined">
          <Scatter items={items} highlight={res ? new Set(res.results.map((r) => r.id)) : undefined} label="PCA scatter of the demo collection" />
          <ul className="mt-3 flex flex-wrap gap-3 text-xs text-muted">
            {Object.entries(CAT_LABEL).map(([c, l]) => <li key={c} className="flex items-center gap-1.5"><span className="h-2.5 w-2.5 rounded-full" style={{ background: CAT_COLOR[c] }} />{l}</li>)}
          </ul>
        </Card>
      </div>

      {cmp && (
        <Card title="Same query, all three indexes" sub={`${cmp.items} vectors · k = ${cmp.k} · ${cmp.metric}. Recall is overlap with the exact brute-force top-k.`}>
          <div className="overflow-x-auto">
            <table className="w-full min-w-[520px] text-left text-sm">
              <thead><tr className="text-xs text-muted"><th className="pb-2 font-medium">Index</th><th className="pb-2 font-medium">Type</th><th className="pb-2 text-right font-medium">Query time</th><th className="pb-2 text-right font-medium">Recall</th><th className="pb-2 pl-4 font-medium">Top ids</th></tr></thead>
              <tbody>
                {ALGOS.map((a) => {
                  const r = cmp.results[a.id];
                  return (
                    <tr key={a.id} className="border-t border-line">
                      <td className="py-2 font-medium">{a.label}</td>
                      <td className="py-2 text-muted">{a.kind}</td>
                      <td className="py-2 text-right font-mono tabular-nums">{r.latency_ms.toFixed(3)} ms</td>
                      <td className="py-2 text-right"><Pill tone={r.recall_vs_bruteforce === 1 ? "ok" : "warn"}>{((r.recall_vs_bruteforce ?? 0) * 100).toFixed(0)}%</Pill></td>
                      <td className="py-2 pl-4 font-mono text-xs text-ink-2">{r.ids.join(", ")}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
          <p className="mt-3 text-xs text-muted">At 20 vectors every index is sub-millisecond and timings are noise; see Benchmarks for measurements at 1k–20k vectors.</p>
        </Card>
      )}

      <Card title="Edit the collection" sub={`Inserts update all three indexes. Capped for the public demo; reset any time.`} actions={<Btn onClick={async () => { await api.reset(); await load(); setRes(null); setCmp(null); }}>Reset to 20 items</Btn>}>
        <form onSubmit={(e) => { e.preventDefault(); void add(); }} className="flex flex-wrap gap-2">
          <label className="sr-only" htmlFor="new">New item text</label>
          <input id="new" value={newText} onChange={(e) => setNewText(e.target.value)} maxLength={200} placeholder="e.g. heap sort algorithm" className="min-w-0 flex-1 rounded-md border border-line-strong px-3 py-2 text-sm" />
          <Btn type="submit" disabled={!newText.trim()}>Insert</Btn>
        </form>
        <ul className="mt-4 grid grid-cols-1 gap-1.5 sm:grid-cols-2">
          {items.map((it) => (
            <li key={it.id} className="flex min-w-0 items-center gap-2 rounded border border-line px-2.5 py-1.5 text-xs">
              <span className="h-2 w-2 shrink-0 rounded-full" style={{ background: CAT_COLOR[it.category] ?? CAT_COLOR.custom }} />
              <span className="min-w-0 flex-1 truncate">#{it.id} {it.text}</span>
              {!it.builtin && <button type="button" onClick={async () => { await api.deleteItem(it.id); await load(); }} className="text-muted hover:text-red-700" aria-label={`Delete item ${it.id}`}>✕</button>}
            </li>
          ))}
        </ul>
      </Card>
    </div>
  );
}
