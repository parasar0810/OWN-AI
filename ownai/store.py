"""A thread-safe vector store that keeps all three indexes in sync."""
from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .distances import METRICS, check_metric
from .indexes import HNSW, BruteForce, KDTree

ALGORITHMS = ("bruteforce", "kdtree", "hnsw")


@dataclass
class Item:
    id: int
    vector: np.ndarray
    text: str
    meta: dict = field(default_factory=dict)


class VectorStore:
    """Stores items with metadata; searches with any algorithm and metric.

    HNSW graphs are metric-specific, so one graph is built lazily per metric on first use
    and then maintained incrementally. (The C++ original built one cosine graph and reused
    it for every metric, which silently degraded euclidean/manhattan results.)
    """

    def __init__(self, dims: int | None = None, hnsw_M: int = 16, hnsw_ef_construction: int = 200):
        self.dims = dims
        self._items: dict[int, Item] = {}
        self._next = 1
        self._lock = threading.RLock()
        self._bf: BruteForce | None = None
        self._kd: KDTree | None = None
        self._hnsw: dict[str, HNSW] = {}
        self._hnsw_cfg = (hnsw_M, hnsw_ef_construction)

    def __len__(self) -> int:
        return len(self._items)

    def _check(self, vec) -> np.ndarray:
        v = np.asarray(vec, dtype=np.float64).reshape(-1)
        if v.size == 0 or not np.all(np.isfinite(v)):
            raise ValueError("Vector must be non-empty and finite.")
        if self.dims is None:
            self.dims = v.size
        if v.size != self.dims:
            raise ValueError(f"Expected a {self.dims}-dimensional vector, got {v.size}.")
        return v

    def _ensure(self) -> None:
        if self._bf is None:
            self._bf, self._kd = BruteForce(self.dims), KDTree(self.dims)

    def add(self, vector, text: str, meta: dict | None = None) -> int:
        with self._lock:
            v = self._check(vector)
            self._ensure()
            item = Item(self._next, v, text, dict(meta or {}))
            self._next += 1
            self._items[item.id] = item
            self._bf.add(item.id, v)
            self._kd.add(item.id, v)
            for g in self._hnsw.values():
                g.add(item.id, v)
            return item.id

    def remove(self, item_id: int) -> bool:
        with self._lock:
            if item_id not in self._items:
                return False
            del self._items[item_id]
            self._bf.remove(item_id)
            self._kd.remove(item_id)
            for g in self._hnsw.values():
                g.remove(item_id)
            return True

    def get(self, item_id: int) -> Item | None:
        return self._items.get(item_id)

    def items(self) -> list[Item]:
        with self._lock:
            return list(self._items.values())

    def hnsw(self, metric: str = "cosine") -> HNSW:
        with self._lock:
            check_metric(metric)
            if metric not in self._hnsw:
                M, efc = self._hnsw_cfg
                g = HNSW(self.dims or 1, metric, M=M, ef_construction=efc)
                for it in self._items.values():
                    g.add(it.id, it.vector)
                self._hnsw[metric] = g
            return self._hnsw[metric]

    def search(self, query, k: int = 5, metric: str = "cosine", algorithm: str = "hnsw", ef: int = 50) -> tuple[list[tuple[float, Item]], float]:
        """Return ([(distance, item)], latency_ms). Latency covers the index query only."""
        if algorithm not in ALGORITHMS:
            raise ValueError(f"Unknown algorithm {algorithm!r}; expected one of {ALGORITHMS}.")
        check_metric(metric)
        if not 1 <= k <= 100:
            raise ValueError("k must be between 1 and 100.")
        with self._lock:
            if not self._items:
                return [], 0.0
            q = self._check(query)
            index = self.hnsw(metric) if algorithm == "hnsw" else (self._bf if algorithm == "bruteforce" else self._kd)
            t0 = time.perf_counter()
            hits = index.search(q, k, metric, ef) if algorithm == "hnsw" else index.search(q, k, metric)
            ms = (time.perf_counter() - t0) * 1000
            return [(d, self._items[i]) for d, i in hits], ms

    def compare(self, query, k: int = 5, metric: str = "cosine", ef: int = 50) -> dict:
        """Run all three algorithms on the same query; recall is measured against brute force."""
        out, truth = {}, None
        for algo in ("bruteforce", "kdtree", "hnsw"):
            hits, ms = self.search(query, k, metric, algo, ef)
            ids = [it.id for _, it in hits]
            if algo == "bruteforce":
                truth = set(ids)
            out[algo] = {"ids": ids, "latency_ms": ms,
                         "recall_vs_bruteforce": (len(truth & set(ids)) / len(truth)) if truth else None}
        return out

    # ---------------------------------------------------------------- persistence
    def save(self, path: Path) -> None:
        with self._lock:
            path = Path(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            ids = sorted(self._items)
            np.save(path.with_suffix(".npy"), np.vstack([self._items[i].vector for i in ids]) if ids else np.zeros((0, self.dims or 0)))
            meta = [{"id": i, "text": self._items[i].text, "meta": self._items[i].meta} for i in ids]
            path.with_suffix(".json").write_text(json.dumps({"dims": self.dims, "next": self._next, "items": meta}), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> VectorStore:
        path = Path(path)
        info = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        X = np.load(path.with_suffix(".npy"), allow_pickle=False)
        store = cls(info["dims"])
        for row, m in zip(X, info["items"]):
            store._next = m["id"]
            store.add(row, m["text"], m["meta"])
        store._next = info["next"]
        return store


__all__ = ["ALGORITHMS", "METRICS", "Item", "VectorStore"]
