"""Correctness of distance metrics and the three indexes (no mocks)."""
import math

import numpy as np
import pytest

from ownai import distances as D
from ownai.indexes import HNSW, BruteForce, KDTree


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    centers = rng.normal(0, 1, (8, 12))
    X = centers[rng.integers(0, 8, 600)] + rng.normal(0, 0.3, (600, 12))
    Q = centers[rng.integers(0, 8, 40)] + rng.normal(0, 0.3, (40, 12))
    return X, Q


def test_metric_values():
    a, b = np.array([1.0, 0.0]), np.array([0.0, 1.0])
    assert D.euclidean(a, b) == pytest.approx(math.sqrt(2))
    assert D.manhattan(a, b) == pytest.approx(2.0)
    assert D.cosine(a, b) == pytest.approx(1.0)
    assert D.cosine(a, 3 * a) == pytest.approx(0.0, abs=1e-12)
    assert D.cosine(a, np.zeros(2)) == 1.0  # zero vector convention, as in the original


@pytest.mark.parametrize("metric", D.METRICS)
def test_vectorised_matches_pairwise(metric, data):
    X, Q = data
    many = D.MANY[metric](Q[0], X[:50])
    pair = np.array([D.PAIR[metric](Q[0], x) for x in X[:50]])
    assert np.allclose(many, pair)


def test_unknown_metric_rejected():
    with pytest.raises(ValueError):
        D.check_metric("hamming")


def fill(idx, X):
    for i, v in enumerate(X):
        idx.add(i, v)
    return idx


@pytest.mark.parametrize("metric", D.METRICS)
def test_bruteforce_is_exact(metric, data):
    X, Q = data
    bf = fill(BruteForce(12), X)
    hits = bf.search(Q[0], 5, metric)
    expected = np.argsort(D.MANY[metric](Q[0], X), kind="stable")[:5]
    assert [i for _, i in hits] == list(expected)
    assert all(hits[j][0] <= hits[j + 1][0] for j in range(4))


@pytest.mark.parametrize("metric", D.METRICS)
def test_kdtree_is_exact_for_every_metric(metric, data):
    """Including cosine, where the original C++ pruning bound was invalid."""
    X, Q = data
    bf, kd = fill(BruteForce(12), X), fill(KDTree(12), X)
    for q in Q:
        a, b = bf.search(q, 10, metric), kd.search(q, 10, metric)
        assert [i for _, i in a] == [i for _, i in b]
        assert np.allclose([d for d, _ in a], [d for d, _ in b], atol=1e-9)


@pytest.mark.parametrize("metric", D.METRICS)
def test_hnsw_recall(metric, data):
    X, Q = data
    bf, g = fill(BruteForce(12), X), fill(HNSW(12, metric), X)
    recall = np.mean([len({i for _, i in bf.search(q, 10, metric)} & {i for _, i in g.search(q, 10)}) / 10 for q in Q])
    assert recall >= 0.95, recall


def test_hnsw_rejects_other_metric(data):
    g = fill(HNSW(12, "cosine"), data[0][:20])
    with pytest.raises(ValueError):
        g.search(data[1][0], 3, "euclidean")


def test_hnsw_is_deterministic(data):
    X, Q = data
    a, b = fill(HNSW(12, "euclidean"), X[:200]), fill(HNSW(12, "euclidean"), X[:200])
    assert a.search(Q[0], 5) == b.search(Q[0], 5)
    assert a.layer_stats() == b.layer_stats()


def test_hnsw_layers_get_sparser(data):
    s = fill(HNSW(12, "euclidean"), data[0]).layer_stats()
    npl = s["nodes_per_layer"]
    assert npl[0] == 600 and all(npl[i] >= npl[i + 1] for i in range(len(npl) - 1))


@pytest.mark.parametrize("cls", [BruteForce, KDTree, lambda d: HNSW(d, "euclidean")])
def test_delete(cls, data):
    X, Q = data
    idx = fill(cls(12), X[:100])
    top = idx.search(X[3], 1, "euclidean")[0][1]
    assert top == 3
    idx.remove(3)
    assert 3 not in [i for _, i in idx.search(X[3], 10, "euclidean")]


def test_empty_indexes_return_nothing():
    q = np.zeros(4)
    assert BruteForce(4).search(q, 3, "cosine") == []
    assert KDTree(4).search(q, 3, "cosine") == []
    assert HNSW(4).search(q, 3) == []


def test_k_larger_than_collection(data):
    X, Q = data
    for idx in (fill(BruteForce(12), X[:4]), fill(KDTree(12), X[:4]), fill(HNSW(12, "euclidean"), X[:4])):
        assert len(idx.search(Q[0], 10, "euclidean")) == 4


def _reachable_layer0(g):
    seen, stack = {g.entry}, [g.entry]
    while stack:
        for m in g._links[stack.pop()][0]:
            if m not in seen:
                seen.add(m)
                stack.append(m)
    return len(seen)


def test_heuristic_fixes_original_fragmentation(data):
    """Regression: the original 'keep M closest' selection fragments layer 0 on clustered
    data; the paper's heuristic keeps it connected and restores recall."""
    X, Q = data
    bf = fill(BruteForce(12), X)
    orig, fixed = fill(HNSW(12, "euclidean", heuristic=False), X), fill(HNSW(12, "euclidean"), X)
    assert _reachable_layer0(fixed) == len(X) > _reachable_layer0(orig)

    def recall(g):
        return np.mean([len({i for _, i in bf.search(q, 10, "euclidean")} & {i for _, i in g.search(q, 10)}) / 10 for q in Q])

    assert recall(fixed) > recall(orig)
