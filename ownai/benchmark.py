"""Reproducible benchmark: brute force vs KD-tree vs HNSW.

Data: seeded Gaussian clusters (more realistic than uniform noise, which makes every
index look the same). For each (N, d) configuration it measures index build time, query
latency (median / p95 over Q queries) and recall@k against exact brute-force results.

    python -m ownai.benchmark                 # default grid, writes benchmarks/results.json
    python -m ownai.benchmark --quick         # small grid for CI / smoke checks
"""
from __future__ import annotations

import argparse
import json
import platform
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .indexes import HNSW, BruteForce, KDTree


def make_data(n: int, d: int, q: int, seed: int, clusters: int = 32) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    centers = rng.normal(0, 1, (clusters, d))
    assign = rng.integers(0, clusters, n + q)
    pts = centers[assign] + rng.normal(0, 0.35, (n + q, d))
    return pts[:n], pts[n:]


def run(n: int, d: int, q: int, k: int, metric: str, seed: int, ef: int) -> dict:
    X, Q = make_data(n, d, q, seed)
    out = {"n": n, "dims": d, "queries": q, "k": k, "metric": metric, "ef_search": ef, "indexes": {}}
    truth = None
    for name, factory in (("bruteforce", lambda: BruteForce(d)), ("kdtree", lambda: KDTree(d)),
                          ("hnsw", lambda: HNSW(d, metric, M=16, ef_construction=200, seed=seed))):
        idx = factory()
        t0 = time.perf_counter()
        for i, v in enumerate(X):
            idx.add(i, v)
        if name == "kdtree":
            idx.search(Q[0], k, metric)  # the tree is built lazily on first query; include it in build time
        build_s = time.perf_counter() - t0
        lat, results = [], []
        for v in Q:
            t = time.perf_counter()
            hits = idx.search(v, k, metric) if name != "hnsw" else idx.search(v, k, metric, ef)
            lat.append((time.perf_counter() - t) * 1000)
            results.append([i for _, i in hits])
        if name == "bruteforce":
            truth = results
        recall = statistics.fmean(len(set(r) & set(t)) / k for r, t in zip(results, truth))
        lat.sort()
        out["indexes"][name] = {
            "build_s": round(build_s, 4),
            "query_ms_median": round(statistics.median(lat), 4),
            "query_ms_p95": round(lat[int(0.95 * (len(lat) - 1))], 4),
            "qps": round(1000 / statistics.fmean(lat), 1),
            "recall_at_k": round(recall, 4),
        }
        print(f"N={n:>6} d={d:>4} {name:<10} build {build_s:8.2f}s  median {out['indexes'][name]['query_ms_median']:8.3f} ms  recall@{k} {recall:.3f}", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default="benchmarks/results.json")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--metric", default="euclidean", choices=["euclidean", "cosine", "manhattan"])
    ap.add_argument("--grid", default="", help="Comma-separated NxD list, e.g. 1000x16,5000x128")
    ap.add_argument("--queries", type=int, default=0)
    a = ap.parse_args()
    if a.grid:
        grid = [tuple(int(x) for x in g.lower().split("x")) for g in a.grid.split(",")]
    else:
        grid = [(1000, 16), (2000, 128)] if a.quick else [(1000, 16), (5000, 16), (10000, 16), (2000, 128), (5000, 128), (2000, 768)]
    q, k, ef = (50, 10, 50) if a.quick else (200, 10, 50)
    if a.queries:
        q = a.queries
    runs = [run(n, d, q, k, a.metric, a.seed, ef) for n, d in grid]
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "method": "Seeded Gaussian clusters (32 centres, sigma 0.35). Recall@k is measured against exact brute-force results. "
                  "Latency is wall-clock per query, single-threaded Python + NumPy; KD-tree build time includes its lazy first build.",
        "config": {"seed": a.seed, "metric": a.metric, "k": k, "ef_search": ef, "hnsw": {"M": 16, "ef_construction": 200}, "kdtree_leaf_size": KDTree.LEAF},
        "hardware": {"platform": platform.platform(), "processor": platform.processor(), "python": platform.python_version(),
                     "numpy": np.__version__},
        "runs": runs,
    }
    path = Path(a.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
