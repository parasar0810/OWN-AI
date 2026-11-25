import { useEffect, useState } from "react";
import { METRICS, api, type Hnsw, type Item, type KdNode, type Metric } from "../api";
import { Card, Err, Scatter, Seg } from "../ui";

function KdTreeView({ nodes, leaf }: { nodes: KdNode[]; leaf: number }) {
  const maxDepth = Math.max(...nodes.map((n) => n.depth));
  const W = 700, rowH = 64;
  const x = (path: string) => {
    let lo = 0, hi = 1;
    for (const c of path) { const m = (lo + hi) / 2; if (c === "L") hi = m; else lo = m; }
    return ((lo + hi) / 2) * W;
  };
  const byPath = new Map(nodes.map((n) => [n.path, n]));
  return (
    <svg viewBox={`0 0 ${W} ${(maxDepth + 1) * rowH + 10}`} className="h-auto w-full min-w-[620px]" role="img" aria-label="KD-tree split structure (top levels)">
      {nodes.filter((n) => n.path).map((n) => {
        const p = byPath.get(n.path.slice(0, -1));
        return p ? <line key={`e${n.path}`} x1={x(p.path)} y1={p.depth * rowH + 26} x2={x(n.path)} y2={n.depth * rowH + 14} stroke="#cdd2da" /> : null;
      })}
      {nodes.map((n) => (
        <g key={n.path || "root"} transform={`translate(${x(n.path)} ${n.depth * rowH + 20})`}>
          <rect x={-46} y={-14} width={92} height={28} rx={5} fill={n.leaf || n.collapsed ? "#f1f3f6" : "#dbeafe"} stroke={n.leaf || n.collapsed ? "#cdd2da" : "#93c5fd"} />
          <text textAnchor="middle" y={-1} fontSize="10" fontFamily="monospace" fill="#111827">{n.leaf ? `leaf · ${n.size}` : n.collapsed ? `subtree · ${n.size}` : `x${n.axis} < ${n.split}`}</text>
          <text textAnchor="middle" y={10} fontSize="9" fill="#5b6474">{n.leaf || n.collapsed ? "" : `${n.size} pts`}</text>
        </g>
      ))}
      <text x={6} y={(maxDepth + 1) * rowH + 4} fontSize="10" fill="#5b6474">Leaves hold ≤ {leaf} points and are scanned with one vectorised distance call.</text>
    </svg>
  );
}

export function Explorer() {
  const [metric, setMetric] = useState<Metric>("cosine");
  const [items, setItems] = useState<Item[]>([]);
  const [h, setH] = useState<Hnsw | null>(null);
  const [kd, setKd] = useState<{ nodes: KdNode[]; leaf_size: number; size: number } | null>(null);
  const [layer, setLayer] = useState(0);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    Promise.all([api.items(), api.kdtree()]).then(([i, k]) => { setItems(i); setKd(k); }).catch((e) => setError(e.message));
  }, []);
  useEffect(() => {
    api.hnsw(metric).then((x) => { setH(x); setLayer(0); }).catch((e) => setError(e.message));
  }, [metric]);

  const L = h?.layers[layer];
  return (
    <div className="space-y-5">
      <header>
        <p className="font-mono text-xs uppercase tracking-[0.14em] text-blue">Index explorer</p>
        <h1 className="mt-1 text-2xl font-semibold tracking-tight">Look inside the indexes</h1>
        <p className="mt-1 max-w-3xl text-sm text-muted">Both views are generated from the live data structures on the server — real HNSW edges and real KD-tree split values — not illustrations.</p>
      </header>
      {error && <Err>{error}</Err>}

      <Card title="HNSW graph, layer by layer" sub={h ? `${h.metric} graph · M = ${h.M} · ef_construction = ${h.ef_construction} · entry point #${h.entry}` : "Loading…"}
        actions={<Seg label="Metric" value={metric} onChange={setMetric} options={METRICS.map((m) => ({ id: m, label: m }))} />}>
        {h && L && (
          <div className="grid gap-5 lg:grid-cols-[minmax(0,1.4fr)_minmax(0,1fr)]">
            <div>
              <Scatter items={items.filter((i) => L.nodes.includes(i.id))} edges={L.edges} label={`HNSW layer ${layer}: ${L.nodes.length} nodes, ${L.edges.length} undirected edges`} />
              <p className="mt-2 text-xs text-muted">Node positions: PCA of the vectors. Edges: the graph’s actual neighbour links on this layer.</p>
            </div>
            <div className="space-y-3">
              <div role="tablist" aria-label="Layer" className="flex flex-wrap gap-1.5">
                {h.layers.map((l) => (
                  <button key={l.layer} role="tab" type="button" aria-selected={layer === l.layer} onClick={() => setLayer(l.layer)}
                    className={`rounded-md border px-2.5 py-1 font-mono text-xs ${layer === l.layer ? "border-blue bg-blue-soft text-blue" : "border-line text-muted"}`}>layer {l.layer}</button>
                ))}
              </div>
              <table className="w-full text-sm">
                <thead><tr className="text-xs text-muted"><th className="pb-1 text-left font-medium">Layer</th><th className="pb-1 text-right font-medium">Nodes</th><th className="pb-1 text-right font-medium">Directed links</th></tr></thead>
                <tbody>{h.nodes_per_layer.map((n, i) => <tr key={i} className="border-t border-line"><td className="py-1.5 font-mono">{i}</td><td className="py-1.5 text-right font-mono">{n}</td><td className="py-1.5 text-right font-mono">{h.directed_edges_per_layer[i]}</td></tr>)}</tbody>
              </table>
              <p className="text-xs leading-relaxed text-muted">Each node draws its top layer from a geometric distribution (mL = 1/ln M), so higher layers are sparse “express lanes”. A search descends greedily from the top, then runs a beam search of width ef on layer 0.</p>
            </div>
          </div>
        )}
      </Card>

      <Card title="KD-tree splits (top levels)" sub={kd ? `${kd.size} points · median split on the widest dimension · exact search with branch-and-bound pruning` : "Loading…"}>
        {kd && kd.nodes.length > 0 && <div className="overflow-x-auto" tabIndex={0}><KdTreeView nodes={kd.nodes} leaf={kd.leaf_size} /></div>}
        <p className="mt-3 text-xs leading-relaxed text-muted">A subtree is skipped when the distance to its splitting plane already exceeds the k-th best distance. That bound holds for euclidean and manhattan distance; for cosine the tree searches L2-normalised vectors, because the plane bound is not valid for cosine distance directly.</p>
      </Card>
    </div>
  );
}
