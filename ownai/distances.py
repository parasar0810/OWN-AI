"""Distance metrics, implemented with NumPy.

All functions return a *distance* (smaller = more similar), matching the original C++:
- euclidean(a, b) = ||a - b||_2
- manhattan(a, b) = ||a - b||_1
- cosine(a, b)    = 1 - (a . b) / (||a|| ||b||), and 1.0 if either vector is ~0

``*_many`` variants compute the distance from one query to every row of a matrix in a
single vectorised call; the indexes use them so Python loops stay out of the hot path.
"""
from __future__ import annotations

from collections.abc import Callable

import numpy as np

METRICS = ("cosine", "euclidean", "manhattan")
_EPS = 1e-9


def euclidean(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))


def manhattan(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.abs(a - b).sum())


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = float(np.dot(a, a)), float(np.dot(b, b))
    if na < _EPS or nb < _EPS:
        return 1.0
    return float(1.0 - np.dot(a, b) / (np.sqrt(na) * np.sqrt(nb)))


def euclidean_many(q: np.ndarray, X: np.ndarray) -> np.ndarray:
    return np.linalg.norm(X - q, axis=1)


def manhattan_many(q: np.ndarray, X: np.ndarray) -> np.ndarray:
    return np.abs(X - q).sum(axis=1)


def cosine_many(q: np.ndarray, X: np.ndarray) -> np.ndarray:
    qn = float(np.dot(q, q))
    xn = np.einsum("ij,ij->i", X, X)
    out = np.ones(len(X), dtype=np.float64)
    if qn < _EPS:
        return out
    ok = xn >= _EPS
    out[ok] = 1.0 - (X[ok] @ q) / (np.sqrt(xn[ok]) * np.sqrt(qn))
    return out


PAIR: dict[str, Callable[[np.ndarray, np.ndarray], float]] = {"cosine": cosine, "euclidean": euclidean, "manhattan": manhattan}
MANY: dict[str, Callable[[np.ndarray, np.ndarray], np.ndarray]] = {
    "cosine": cosine_many,
    "euclidean": euclidean_many,
    "manhattan": manhattan_many,
}


def check_metric(metric: str) -> str:
    if metric not in METRICS:
        raise ValueError(f"Unknown metric {metric!r}; expected one of {METRICS}.")
    return metric


def normalize_rows(X: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(X, axis=1, keepdims=True)
    return np.divide(X, n, out=np.zeros_like(X), where=n >= _EPS)
