export type Metric = "cosine" | "euclidean" | "manhattan";
export type Algo = "bruteforce" | "kdtree" | "hnsw";
export const ALGOS: { id: Algo; label: string; kind: string }[] = [
  { id: "bruteforce", label: "Brute force", kind: "exact · O(N·d)" },
  { id: "kdtree", label: "KD-tree", kind: "exact · branch & bound" },
  { id: "hnsw", label: "HNSW", kind: "approximate · graph" },
];
export const METRICS: Metric[] = ["cosine", "euclidean", "manhattan"];

export type Item = { id: number; text: string; category: string; builtin: boolean; vector: number[]; xy?: [number, number]; distance?: number };
export type SearchRes = { results: Item[]; latency_ms: number; algorithm: Algo; metric: Metric; query_vector: number[]; keyword_scores: Record<string, number> | null; encoder: string };
export type CompareRes = { metric: Metric; k: number; items: number; results: Record<Algo, { ids: number[]; latency_ms: number; recall_vs_bruteforce: number | null }> };
export type Status = {
  llm: { provider: string; available: boolean; embed_model: string; gen_model: string; max_doc_chars: number; installed_models?: string[] };
  demo: { items: number; dims: number; max_items: number };
  documents: { docs: number; chunks: number; dims: number | null; private?: boolean };
};
export type Hnsw = { metric: Metric; top_layer: number; entry: number; nodes_per_layer: number[]; directed_edges_per_layer: number[]; M: number; ef_construction: number; layers: { layer: number; nodes: number[]; edges: [number, number][] }[] };
export type KdNode = { path: string; depth: number; leaf: boolean; axis?: number; split?: number; size: number; collapsed?: boolean };
export type Bench = { available: false; message: string } | { available: true; generated_at: string; method: string; config: Record<string, unknown>; hardware: Record<string, string>; runs: BenchRun[] };
export type BenchRun = { n: number; dims: number; queries: number; k: number; metric: string; ef_search: number; indexes: Record<Algo, { build_s: number; query_ms_median: number; query_ms_p95: number; qps: number; recall_at_k: number }> };
export type Doc = { id: number; title: string; chunks: number; words: number; preview: string };
export type Passage = { id: number; title: string; chunk: number; of: number; distance: number; relevant: boolean; text: string; n?: number; cited?: boolean };
export type AskRes = { answer: string | null; grounded: boolean; sources: Passage[]; model: string | null; embed_model: string; message: string | null };

export class ApiError extends Error {
  code: string;
  status: number;
  constructor(code: string, message: string, status: number) {
    super(message);
    this.code = code;
    this.status = status;
  }
}

async function req<T>(path: string, init?: RequestInit): Promise<T> {
  let r: Response;
  try {
    r = await fetch(path, { headers: init?.body ? { "Content-Type": "application/json" } : undefined, ...init });
  } catch {
    throw new ApiError("network", "Could not reach the OWN-AI server.", 0);
  }
  const body = await r.json().catch(() => null);
  if (!r.ok) {
    const e = body?.error ?? (Array.isArray(body?.detail) ? { code: "invalid_input", message: body.detail[0]?.msg } : {});
    throw new ApiError(e.code ?? "http_error", e.message ?? `Request failed (${r.status})`, r.status);
  }
  return body as T;
}

const post = <T,>(p: string, b: unknown) => req<T>(p, { method: "POST", body: JSON.stringify(b) });

export const api = {
  status: () => req<Status>("/api/status"),
  items: () => req<Item[]>("/api/items"),
  addItem: (text: string) => post<{ id: number }>("/api/items", { text }),
  deleteItem: (id: number) => req<{ deleted: number }>(`/api/items/${id}`, { method: "DELETE" }),
  reset: () => post<{ items: number }>("/api/demo/reset", {}),
  search: (query: string, k: number, metric: Metric, algorithm: Algo) => post<SearchRes>("/api/search", { query, k, metric, algorithm }),
  compare: (query: string, k: number, metric: Metric) => post<CompareRes>("/api/compare", { query, k, metric }),
  hnsw: (metric: Metric) => req<Hnsw>(`/api/index/hnsw?metric=${metric}`),
  kdtree: () => req<{ nodes: KdNode[]; leaf_size: number; size: number }>("/api/index/kdtree"),
  bench: () => req<Bench>("/api/benchmarks"),
  docs: () => req<Doc[]>("/api/documents"),
  addDoc: (title: string, text: string) => post<Doc & { dims: number }>("/api/documents", { title, text }),
  deleteDoc: (id: number) => req(`/api/documents/${id}`, { method: "DELETE" }),
  ask: (question: string, k: number) => post<AskRes>("/api/ask", { question, k }),
};
