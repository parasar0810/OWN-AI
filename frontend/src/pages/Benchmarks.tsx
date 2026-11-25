import { Fragment, useEffect, useState } from "react";
import { ALGOS, api, type Bench } from "../api";
import { Card, Err } from "../ui";

const COLOR = { bruteforce: "#6b7280", kdtree: "#7c3aed", hnsw: "#2563eb" } as const;

export function Benchmarks() {
  const [b, setB] = useState<Bench | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => { api.bench().then(setB).catch((e) => setError(e.message)); }, []);

  return (
    <div className="space-y-5">
      <header>
        <p className="font-mono text-xs uppercase tracking-[0.14em] text-blue">Benchmarks</p>
        <h1 className="mt-1 text-2xl font-semibold tracking-tight">Latency vs recall, measured</h1>
        <p className="mt-1 max-w-3xl text-sm text-muted">Produced by <code className="font-mono text-ink-2">python -m ownai.benchmark</code>. Every number below comes from that run’s results file.</p>
      </header>
      {error && <Err>{error}</Err>}
      {b && !b.available && <Card><p className="text-sm text-muted">{b.message}</p></Card>}
      {b && b.available && (
        <>
          <Card title="Median query latency (ms, log scale)" sub="Lower is better. One bar per index for each dataset size and dimension.">
            <ul className="mb-3 flex flex-wrap gap-4 text-xs text-muted" aria-label="Legend">
              {ALGOS.map((a) => <li key={a.id} className="flex items-center gap-1.5"><span className="h-2.5 w-2.5 rounded-sm" style={{ background: COLOR[a.id] }} />{a.label}</li>)}
            </ul>
            <div className="space-y-4">
              {b.runs.map((r) => {
                const max = Math.max(...b.runs.flatMap((x) => ALGOS.map((a) => x.indexes[a.id].query_ms_median)));
                const scale = (v: number) => (Math.log10(v * 100 + 1) / Math.log10(max * 100 + 1)) * 100;
                return (
                  <div key={`${r.n}-${r.dims}`} className="grid gap-2 sm:grid-cols-[9rem_1fr]">
                    <p className="font-mono text-xs text-ink-2">N={r.n.toLocaleString()} · d={r.dims}</p>
                    <div className="space-y-1">
                      {ALGOS.map((a) => {
                        const v = r.indexes[a.id];
                        return (
                          <div key={a.id} className="grid grid-cols-[1fr_8rem] items-center gap-2" title={`${a.label}: ${v.query_ms_median} ms`}>
                            <div className="h-3 rounded-sm bg-subtle"><div className="h-3 rounded-sm" style={{ width: `${Math.max(scale(v.query_ms_median), 1)}%`, background: COLOR[a.id] }} /></div>
                            <span className="font-mono text-[0.72rem] tabular-nums text-ink-2">{v.query_ms_median.toFixed(3)} ms</span>
                          </div>
                        );
                      })}
                    </div>
                  </div>
                );
              })}
            </div>
          </Card>

          <Card title="Full results" sub={`k = ${String(b.config.k)} · ${String(b.config.metric)} · HNSW ef_search = ${String(b.config.ef_search)} · seed ${String(b.config.seed)}`}>
            <div className="overflow-x-auto">
              <table className="w-full min-w-[720px] text-left text-sm">
                <thead><tr className="text-xs text-muted"><th className="pb-2 font-medium">Dataset</th><th className="pb-2 font-medium">Index</th><th className="pb-2 text-right font-medium">Build (s)</th><th className="pb-2 text-right font-medium">Median (ms)</th><th className="pb-2 text-right font-medium">p95 (ms)</th><th className="pb-2 text-right font-medium">QPS</th><th className="pb-2 text-right font-medium">Recall@k</th></tr></thead>
                <tbody>
                  {b.runs.flatMap((r) => ALGOS.map((a, i) => {
                    const v = r.indexes[a.id];
                    return (
                      <tr key={`${r.n}-${r.dims}-${a.id}`} className={i === 0 ? "border-t-2 border-line-strong" : "border-t border-line"}>
                        <td className="py-1.5 font-mono text-xs">{i === 0 ? `N=${r.n.toLocaleString()} d=${r.dims}` : ""}</td>
                        <td className="py-1.5">{a.label}</td>
                        <td className="py-1.5 text-right font-mono tabular-nums">{v.build_s.toFixed(2)}</td>
                        <td className="py-1.5 text-right font-mono tabular-nums">{v.query_ms_median.toFixed(3)}</td>
                        <td className="py-1.5 text-right font-mono tabular-nums">{v.query_ms_p95.toFixed(3)}</td>
                        <td className="py-1.5 text-right font-mono tabular-nums">{v.qps.toLocaleString()}</td>
                        <td className="py-1.5 text-right font-mono tabular-nums">{v.recall_at_k.toFixed(3)}</td>
                      </tr>
                    );
                  }))}
                </tbody>
              </table>
            </div>
          </Card>

          <div className="grid gap-5 md:grid-cols-2">
            <Card title="Method"><p className="text-sm leading-relaxed text-ink-2">{b.method}</p></Card>
            <Card title="Hardware & software">
              <dl className="grid grid-cols-[6rem_1fr] gap-y-1 text-sm">
                {Object.entries(b.hardware).map(([k, v]) => <Fragment key={k}><dt className="text-muted">{k}</dt><dd className="font-mono text-xs text-ink-2">{v}</dd></Fragment>)}
                <dt className="text-muted">generated</dt><dd className="font-mono text-xs text-ink-2">{b.generated_at}</dd>
              </dl>
            </Card>
          </div>
        </>
      )}
    </div>
  );
}
