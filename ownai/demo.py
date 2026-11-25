"""The 16-dimensional demo collection and keyword encoder, ported from the original project.

The 20 vectors and the keyword lists are copied from the C++ ``loadDemo`` and the original
web UI's ``textToEmbedding``. Dimensions 0-3 encode "computer science", 4-7 "math",
8-11 "food", 12-15 "sports".

This encoder is a **hand-built toy for visualising index behaviour**, not a learned
embedding. Real semantic search uses Ollama embeddings (see ``rag.py``). The original
added random jitter; this port is deterministic so results are reproducible and testable.
"""
from __future__ import annotations

import numpy as np

DIMS = 16

DEMO: list[tuple[str, str, list[float]]] = [
    ("Linked List: nodes connected by pointers", "cs", [0.90, 0.85, 0.72, 0.68, 0.12, 0.08, 0.15, 0.10, 0.05, 0.08, 0.06, 0.09, 0.07, 0.11, 0.08, 0.06]),
    ("Binary Search Tree: O(log n) search and insert", "cs", [0.88, 0.82, 0.78, 0.74, 0.15, 0.10, 0.08, 0.12, 0.06, 0.07, 0.08, 0.05, 0.09, 0.06, 0.07, 0.10]),
    ("Dynamic Programming: memoization overlapping subproblems", "cs", [0.82, 0.76, 0.88, 0.80, 0.20, 0.18, 0.12, 0.09, 0.07, 0.06, 0.08, 0.07, 0.08, 0.09, 0.06, 0.07]),
    ("Graph BFS and DFS: breadth and depth first traversal", "cs", [0.85, 0.80, 0.75, 0.82, 0.18, 0.14, 0.10, 0.08, 0.06, 0.09, 0.07, 0.06, 0.10, 0.08, 0.09, 0.07]),
    ("Hash Table: O(1) lookup with collision chaining", "cs", [0.87, 0.78, 0.70, 0.76, 0.13, 0.11, 0.09, 0.14, 0.08, 0.07, 0.06, 0.08, 0.07, 0.10, 0.08, 0.09]),
    ("Calculus: derivatives integrals and limits", "math", [0.12, 0.15, 0.18, 0.10, 0.91, 0.86, 0.78, 0.72, 0.08, 0.06, 0.07, 0.09, 0.07, 0.08, 0.06, 0.10]),
    ("Linear Algebra: matrices eigenvalues eigenvectors", "math", [0.20, 0.18, 0.15, 0.12, 0.88, 0.90, 0.82, 0.76, 0.09, 0.07, 0.08, 0.06, 0.10, 0.07, 0.08, 0.09]),
    ("Probability: distributions random variables Bayes theorem", "math", [0.15, 0.12, 0.20, 0.18, 0.84, 0.80, 0.88, 0.82, 0.07, 0.08, 0.06, 0.10, 0.09, 0.06, 0.09, 0.08]),
    ("Number Theory: primes modular arithmetic RSA cryptography", "math", [0.22, 0.16, 0.14, 0.20, 0.80, 0.85, 0.76, 0.90, 0.08, 0.09, 0.07, 0.06, 0.08, 0.10, 0.07, 0.06]),
    ("Combinatorics: permutations combinations generating functions", "math", [0.18, 0.20, 0.16, 0.14, 0.86, 0.78, 0.84, 0.80, 0.06, 0.07, 0.09, 0.08, 0.06, 0.09, 0.10, 0.07]),
    ("Neapolitan Pizza: wood-fired dough San Marzano tomatoes", "food", [0.08, 0.06, 0.09, 0.07, 0.07, 0.08, 0.06, 0.09, 0.90, 0.86, 0.78, 0.72, 0.08, 0.06, 0.09, 0.07]),
    ("Sushi: vinegared rice raw fish and nori rolls", "food", [0.06, 0.08, 0.07, 0.09, 0.09, 0.06, 0.08, 0.07, 0.86, 0.90, 0.82, 0.76, 0.07, 0.09, 0.06, 0.08]),
    ("Ramen: noodle soup with chashu pork and soft-boiled eggs", "food", [0.09, 0.07, 0.06, 0.08, 0.08, 0.09, 0.07, 0.06, 0.82, 0.78, 0.90, 0.84, 0.09, 0.07, 0.08, 0.06]),
    ("Tacos: corn tortillas with carnitas salsa and cilantro", "food", [0.07, 0.09, 0.08, 0.06, 0.06, 0.07, 0.09, 0.08, 0.78, 0.82, 0.86, 0.90, 0.06, 0.08, 0.07, 0.09]),
    ("Croissant: laminated pastry with buttery flaky layers", "food", [0.06, 0.07, 0.10, 0.09, 0.10, 0.06, 0.07, 0.10, 0.85, 0.80, 0.76, 0.82, 0.09, 0.07, 0.10, 0.06]),
    ("Basketball: fast-paced shooting dribbling slam dunks", "sports", [0.09, 0.07, 0.08, 0.10, 0.08, 0.09, 0.07, 0.06, 0.08, 0.07, 0.09, 0.06, 0.91, 0.85, 0.78, 0.72]),
    ("Football: tackles touchdowns field goals and strategy", "sports", [0.07, 0.09, 0.06, 0.08, 0.09, 0.07, 0.10, 0.08, 0.07, 0.09, 0.08, 0.07, 0.87, 0.89, 0.82, 0.76]),
    ("Tennis: racket volleys groundstrokes and Wimbledon serves", "sports", [0.08, 0.06, 0.09, 0.07, 0.07, 0.08, 0.06, 0.09, 0.09, 0.06, 0.07, 0.08, 0.83, 0.80, 0.88, 0.82]),
    ("Chess: openings endgames tactics strategic board game", "sports", [0.25, 0.20, 0.22, 0.18, 0.22, 0.18, 0.20, 0.15, 0.06, 0.08, 0.07, 0.09, 0.80, 0.84, 0.78, 0.90]),
    ("Swimming: butterfly freestyle backstroke Olympic competition", "sports", [0.06, 0.08, 0.07, 0.09, 0.08, 0.06, 0.09, 0.07, 0.10, 0.08, 0.06, 0.07, 0.85, 0.82, 0.86, 0.80]),
]

KEYWORDS: dict[str, list[str]] = {
    "cs": ["algorithm", "data", "tree", "graph", "array", "linked", "hash", "stack", "queue", "sort", "binary", "dynamic", "programming", "recursion", "complexity", "pointer", "node", "search", "insert", "bfs", "dfs", "heap", "trie"],
    "math": ["calculus", "matrix", "probability", "theorem", "integral", "derivative", "linear", "algebra", "equation", "function", "prime", "modular", "combinatorics", "permutation", "eigenvalue", "statistics", "proof"],
    "food": ["food", "pizza", "sushi", "ramen", "pasta", "recipe", "cook", "eat", "restaurant", "dish", "ingredient", "flavor", "spice", "noodle", "bread", "croissant", "taco", "fish", "rice", "soup"],
    "sports": ["sport", "basketball", "football", "tennis", "chess", "swim", "game", "play", "score", "team", "athlete", "competition", "match", "tournament", "olympic", "dribble", "tackle", "serve"],
}
_BLOCKS = {"cs": 0, "math": 4, "food": 8, "sports": 12}


def encode_keywords(text: str) -> tuple[np.ndarray, dict[str, float]]:
    """Deterministic port of the original UI's keyword encoder. Returns (vector, category scores)."""
    words = text.lower().split()
    scores = dict.fromkeys(KEYWORDS, 0.0)
    for w in words:
        for cat, kws in KEYWORDS.items():
            if any(kw in w or kw.startswith(w) for kw in kws):
                scores[cat] += 0.35
    mx = max(max(scores.values()), 0.01)
    emb = np.full(DIMS, 0.08)
    for cat, start in _BLOCKS.items():
        if scores[cat] < 0.01:
            continue
        b = min(scores[cat] / mx * 0.88, 0.94)
        emb[start:start + 4] = [max(0.05, b), max(0.05, b), max(0.05, b * 0.92), max(0.05, b * 0.87)]
    return emb, scores


def pca_2d(X: np.ndarray) -> np.ndarray:
    """Project rows to 2-D with PCA (SVD of the centred matrix) for the scatter plot."""
    if len(X) < 2:
        return np.zeros((len(X), 2))
    Xc = X - X.mean(axis=0)
    _, _, vt = np.linalg.svd(Xc, full_matrices=False)
    return Xc @ vt[:2].T
