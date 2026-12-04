"""kNN router baseline: a query's success chance per route is the mean label of its k
nearest training queries. Same policy as NeuroRoute, simpler model.

Two settings: the frozen router uses all features (embedding and simple signals) with k = 10
and a plain mean. The "embedding-only" variant looks at the 384 embedding dimensions only
(the signals are about five times larger and would otherwise decide who the neighbours are),
k = 30, with closer neighbours weighted more."""

from __future__ import annotations

import numpy as np
from sklearn.neighbors import NearestNeighbors


class KNNModel:
    """Fits one route's labels; exposes predict_proba like a classifier."""

    def __init__(
        self,
        nn: NearestNeighbors,
        labels: np.ndarray,
        n_cols: int | None = None,
        weighted: bool = False,
    ):
        self.nn = nn
        self.labels = labels
        self.n_cols = n_cols  # use only the first n_cols features (the embedding)
        self.weighted = weighted

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        # getattr: bundles saved before these settings existed (router_v1) load without them
        n_cols, weighted = getattr(self, "n_cols", None), getattr(self, "weighted", False)
        Xc = X if n_cols is None else X[:, :n_cols]
        if weighted:
            dist, idx = self.nn.kneighbors(Xc)
            w = 1.0 / (dist + 1e-6)
            p = (self.labels[idx] * w).sum(axis=1) / w.sum(axis=1)
        else:
            idx = self.nn.kneighbors(Xc, return_distance=False)
            p = self.labels[idx].mean(axis=1)
        return np.column_stack([1 - p, p])


def fit_knn(
    X: np.ndarray,
    Y: np.ndarray,
    routes: list[str],
    k: int = 10,
    n_cols: int | None = None,
    weighted: bool = False,
) -> dict[str, KNNModel]:
    """Y: (n_queries, n_routes) 0/1 matrix."""
    Xc = X if n_cols is None else X[:, :n_cols]
    nn = NearestNeighbors(n_neighbors=min(k, len(X)), metric="cosine").fit(Xc)
    return {r: KNNModel(nn, Y[:, j].astype(float), n_cols, weighted) for j, r in enumerate(routes)}
