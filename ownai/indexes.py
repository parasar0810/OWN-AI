"""Three k-nearest-neighbour indexes, written from scratch (no FAISS/hnswlib/scikit-learn).

All indexes store integer ids and float64 vectors and return ``[(distance, id), ...]``
sorted by ascending distance.

- BruteForce: exact. One vectorised distance computation over all vectors, O(N·d).
- KDTree:     exact. Median-split binary tree with leaf buckets and branch-and-bound pruning.
- HNSW:       approximate. Hierarchical Navigable Small World graph (Malkov & Yashunin),
              a Python port of the original C++ implementation's algorithm and defaults.
"""
from __future__ import annotations

import heapq
import math
import random

import numpy as np

from .distances import MANY, PAIR, check_metric, normalize_rows

Hit = tuple[float, int]


def _topk(dists: np.ndarray, ids: np.ndarray, k: int) -> list[Hit]:
    if len(dists) == 0:
        return []
    k = min(k, len(dists))
    part = np.argpartition(dists, k - 1)[:k]
    order = part[np.argsort(dists[part], kind="stable")]
    return [(float(dists[i]), int(ids[i])) for i in order]


# --------------------------------------------------------------------------- brute force
class BruteForce:
    name = "bruteforce"

    def __init__(self, dims: int):
        self.dims = dims
        self._ids: list[int] = []
        self._vecs: list[np.ndarray] = []
        self._matrix: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self._ids)

    def add(self, item_id: int, vec: np.ndarray) -> None:
        self._ids.append(item_id)
        self._vecs.append(vec)
        self._matrix = None

    def remove(self, item_id: int) -> None:
        i = self._ids.index(item_id)
        del self._ids[i], self._vecs[i]
        self._matrix = None

    def search(self, q: np.ndarray, k: int, metric: str) -> list[Hit]:
        if not self._ids:
            return []
        if self._matrix is None:
            self._matrix = np.vstack(self._vecs)
        return _topk(MANY[check_metric(metric)](q, self._matrix), np.asarray(self._ids), k)


# --------------------------------------------------------------------------- KD-tree
class KDTree:
    """Exact k-NN for euclidean, manhattan and cosine.

    Pruning uses the distance from the query to the splitting hyperplane, |q[ax] - split|.
    That is a valid lower bound for euclidean and manhattan distance. It is **not** a valid
    bound for cosine distance, which the original C++ used anyway (making cosine KD-tree
    results occasionally wrong). Here cosine search runs on L2-normalised vectors with
    euclidean distance, then converts: for unit vectors, 1 - cos = ||a - b||² / 2.
    The tree is rebuilt lazily after inserts or deletes; KD-trees do not rebalance incrementally.
    """

    name = "kdtree"
    LEAF = 16

    def __init__(self, dims: int):
        self.dims = dims
        self._data: dict[int, np.ndarray] = {}
        self._trees: dict[str, tuple] = {}  # space -> (X, ids, root)

    def __len__(self) -> int:
        return len(self._data)

    def add(self, item_id: int, vec: np.ndarray) -> None:
        self._data[item_id] = vec
        self._trees.clear()

    def remove(self, item_id: int) -> None:
        del self._data[item_id]
        self._trees.clear()

    def _build(self, space: str):
        ids = np.fromiter(self._data.keys(), dtype=np.int64, count=len(self._data))
        X = np.vstack([self._data[int(i)] for i in ids])
        if space == "unit":
            X = normalize_rows(X)

        def build(idx: np.ndarray, depth: int):
            if len(idx) <= self.LEAF:
                return ("leaf", idx)
            spread = X[idx].max(axis=0) - X[idx].min(axis=0)
            ax = int(np.argmax(spread)) if spread.max() > 0 else depth % self.dims
            vals = X[idx, ax]
            mid = len(idx) // 2
            part = np.argpartition(vals, mid)
            split = float(vals[part[mid]])
            left, right = idx[part[:mid]], idx[part[mid:]]
            return ("node", ax, split, build(left, depth + 1), build(right, depth + 1))

        root = build(np.arange(len(ids)), 0)
        self._trees[space] = (X, ids, root)
        return self._trees[space]

    def search(self, q: np.ndarray, k: int, metric: str) -> list[Hit]:
        check_metric(metric)
        if not self._data:
            return []
        space = "unit" if metric == "cosine" else "raw"
        X, ids, root = self._trees.get(space) or self._build(space)
        dist_metric = "euclidean" if metric == "cosine" else metric
        if metric == "cosine":
            n = float(np.linalg.norm(q))
            if n < 1e-9:  # zero query: every cosine distance is 1.0 by definition
                return [(1.0, int(i)) for i in ids[:k]]
            q = q / n
        many = MANY[dist_metric]
        heap: list[tuple[float, int]] = []  # max-heap via negated distance: (-d, row)

        def visit(node):
            if node[0] == "leaf":
                rows = node[1]
                for d, r in zip(many(q, X[rows]), rows):
                    if len(heap) < k:
                        heapq.heappush(heap, (-d, int(r)))
                    elif d < -heap[0][0]:
                        heapq.heapreplace(heap, (-d, int(r)))
                return
            _, ax, split, left, right = node
            diff = q[ax] - split
            near, far = (left, right) if diff < 0 else (right, left)
            visit(near)
            if len(heap) < k or abs(diff) < -heap[0][0]:
                visit(far)

        visit(root)
        out = sorted((-nd, r) for nd, r in heap)
        if metric == "cosine":
            return [(float(d * d / 2.0), int(ids[r])) for d, r in out]
        return [(float(d), int(ids[r])) for d, r in out]


    def structure(self, max_depth: int = 4) -> dict:
        """Real split structure of the euclidean tree (top levels) for visualisation."""
        if not self._data:
            return {"nodes": [], "leaf_size": self.LEAF, "size": 0}
        X, ids, root = self._trees.get("raw") or self._build("raw")
        nodes = []

        def walk(node, depth, path):
            size = len(node[1]) if node[0] == "leaf" else None
            if node[0] == "leaf":
                nodes.append({"path": path, "depth": depth, "leaf": True, "size": size})
                return len(node[1])
            if depth >= max_depth:
                n = walk_count(node)
                nodes.append({"path": path, "depth": depth, "leaf": False, "collapsed": True, "size": n})
                return n
            _, ax, split, left, right = node
            entry = {"path": path, "depth": depth, "leaf": False, "axis": ax, "split": round(split, 4)}
            nodes.append(entry)
            entry["size"] = walk(left, depth + 1, path + "L") + walk(right, depth + 1, path + "R")
            return entry["size"]

        def walk_count(node):
            return len(node[1]) if node[0] == "leaf" else walk_count(node[3]) + walk_count(node[4])

        walk(root, 0, "")
        return {"nodes": nodes, "leaf_size": self.LEAF, "size": len(ids)}


# --------------------------------------------------------------------------- HNSW
class HNSW:
    """Hierarchical Navigable Small World graph for one fixed metric.

    Defaults follow the original C++: M = 16 links per node (2M on layer 0),
    ef_construction = 200, level multiplier mL = 1/ln(M), RNG seed 42.

    Neighbour selection uses the heuristic from the HNSW paper (Algorithm 4, with
    keepPrunedConnections): a candidate is kept only if it is closer to the base node than
    to every neighbour already kept; remaining slots are filled with the closest pruned
    candidates. The original C++ kept "the M closest", which on clustered data left the
    layer-0 graph fragmented (only 73 of 600 nodes reachable in a test) and capped recall
    at ~93% regardless of ef. ``heuristic=False`` restores the original behaviour.
    """

    name = "hnsw"

    def __init__(self, dims: int, metric: str = "cosine", M: int = 16, ef_construction: int = 200, seed: int = 42,
                 heuristic: bool = True):
        self.dims = dims
        self.metric = check_metric(metric)
        self.M, self.M0, self.ef_construction = M, 2 * M, ef_construction
        self.mL = 1.0 / math.log(M)
        self.heuristic = heuristic
        self._rng = random.Random(seed)
        self._vec: dict[int, np.ndarray] = {}
        self._links: dict[int, list[list[int]]] = {}  # id -> per-layer neighbour lists
        self.entry: int | None = None
        self.top_layer = -1
        self._dist = PAIR[metric]
        self._many = MANY[metric]

    def __len__(self) -> int:
        return len(self._vec)

    def _random_level(self) -> int:
        return int(math.floor(-math.log(1.0 - self._rng.random()) * self.mL))

    def _search_layer(self, q: np.ndarray, entry: int, ef: int, layer: int) -> list[Hit]:
        d0 = self._dist(q, self._vec[entry])
        visited = {entry}
        cand = [(d0, entry)]          # min-heap of candidates to expand
        found = [(-d0, entry)]        # max-heap of the best ef so far
        while cand:
            d, node = heapq.heappop(cand)
            if len(found) >= ef and d > -found[0][0]:
                break
            nbrs = [n for n in self._links[node][layer] if n not in visited] if layer < len(self._links[node]) else []
            if not nbrs:
                continue
            visited.update(nbrs)
            ds = self._many(q, np.vstack([self._vec[n] for n in nbrs]))
            for dn, n in zip(ds, nbrs):
                if len(found) < ef or dn < -found[0][0]:
                    heapq.heappush(cand, (float(dn), n))
                    heapq.heappush(found, (-float(dn), n))
                    if len(found) > ef:
                        heapq.heappop(found)
        return sorted((-nd, n) for nd, n in found)

    def _select(self, base: np.ndarray, cands: list[Hit], m: int) -> list[int]:
        """Pick up to m neighbours from candidates sorted by distance to ``base``."""
        if not self.heuristic or len(cands) <= m:
            return [n for _, n in cands[:m]]
        kept: list[int] = []
        kept_vecs: list[np.ndarray] = []
        pruned: list[int] = []
        for d, n in cands:
            v = self._vec[n]
            if kept_vecs and np.min(self._many(v, np.vstack(kept_vecs))) < d:
                pruned.append(n)  # closer to an existing neighbour than to base: redundant direction
            else:
                kept.append(n)
                kept_vecs.append(v)
            if len(kept) >= m:
                return kept
        return kept + pruned[: m - len(kept)]

    def add(self, item_id: int, vec: np.ndarray) -> None:
        level = self._random_level()
        self._vec[item_id] = vec
        self._links[item_id] = [[] for _ in range(level + 1)]
        if self.entry is None:
            self.entry, self.top_layer = item_id, level
            return
        ep = self.entry
        for layer in range(self.top_layer, level, -1):  # greedy descent above the new node's level
            ep = self._search_layer(vec, ep, 1, layer)[0][1]
        for layer in range(min(self.top_layer, level), -1, -1):
            found = self._search_layer(vec, ep, self.ef_construction, layer)
            max_m = self.M0 if layer == 0 else self.M
            chosen = self._select(vec, found, max_m)
            self._links[item_id][layer] = chosen
            for n in chosen:  # bidirectional links, pruned back to max_m
                links = self._links[n]
                while len(links) <= layer:
                    links.append([])
                links[layer].append(item_id)
                if len(links[layer]) > max_m:
                    ds = self._many(self._vec[n], np.vstack([self._vec[x] for x in links[layer]]))
                    order = np.argsort(ds, kind="stable")
                    links[layer] = self._select(self._vec[n], [(float(ds[i]), links[layer][i]) for i in order], max_m)
            ep = found[0][1]
        if level > self.top_layer:
            self.top_layer, self.entry = level, item_id

    def remove(self, item_id: int) -> None:
        """Remove a node and every link to it. Like the original, this does not repair the
        graph, so heavy deletion can reduce recall; rebuild the index after bulk deletes."""
        if item_id not in self._vec:
            return
        for links in self._links.values():
            for layer in links:
                if item_id in layer:
                    layer.remove(item_id)
        del self._vec[item_id], self._links[item_id]
        if self.entry == item_id:
            if self._links:
                self.entry = max(self._links, key=lambda n: len(self._links[n]) - 1)
                self.top_layer = len(self._links[self.entry]) - 1
            else:
                self.entry, self.top_layer = None, -1

    def search(self, q: np.ndarray, k: int, metric: str | None = None, ef: int = 50) -> list[Hit]:
        if metric is not None and metric != self.metric:
            raise ValueError(f"This HNSW graph was built for {self.metric!r}, not {metric!r}.")
        if self.entry is None:
            return []
        ep = self.entry
        for layer in range(self.top_layer, 0, -1):
            ep = self._search_layer(q, ep, 1, layer)[0][1]
        return self._search_layer(q, ep, max(ef, k), 0)[:k]

    def layer_stats(self) -> dict:
        layers = max((len(v) for v in self._links.values()), default=0)
        nodes = [0] * layers
        edges = [0] * layers
        for links in self._links.values():
            for i, layer in enumerate(links):
                nodes[i] += 1
                edges[i] += len(layer)
        return {"top_layer": self.top_layer, "entry": self.entry, "nodes_per_layer": nodes,
                "directed_edges_per_layer": edges, "M": self.M, "ef_construction": self.ef_construction}

    def graph(self, max_layer_nodes: int = 400) -> dict:
        """Real graph structure for visualisation (truncated per layer for payload size)."""
        out = []
        for layer in range(self.top_layer + 1):
            members = [n for n, links in self._links.items() if len(links) > layer][:max_layer_nodes]
            keep = set(members)
            edges = [(n, m) for n in members for m in self._links[n][layer] if m in keep and n < m]
            out.append({"layer": layer, "nodes": members, "edges": edges})
        return {"layers": out, "entry": self.entry}
