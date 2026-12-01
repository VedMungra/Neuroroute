"""kNN router baseline: a query's success chance per route is the mean label of its k
nearest training queries. Same policy as NeuroRoute, simpler model."""

from __future__ import annotations

import numpy as np
from sklearn.neighbors import NearestNeighbors


class KNNModel:
    """Fits one route's labels; exposes predict_proba like a classifier."""

    def __init__(self, nn: NearestNeighbors, labels: np.ndarray):
        self.nn = nn
        self.labels = labels

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        idx = self.nn.kneighbors(X, return_distance=False)
        p = self.labels[idx].mean(axis=1)
        return np.column_stack([1 - p, p])


def fit_knn(X: np.ndarray, Y: np.ndarray, routes: list[str], k: int = 10) -> dict[str, KNNModel]:
    """Y: (n_queries, n_routes) 0/1 matrix."""
    nn = NearestNeighbors(n_neighbors=min(k, len(X)), metric="cosine").fit(X)
    return {r: KNNModel(nn, Y[:, j].astype(float)) for j, r in enumerate(routes)}
