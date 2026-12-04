"""Per-route success classifiers. Each predicts P(route answers this query correctly).

Labels come from the oracle run: every training query went through every route offline.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import joblib
import numpy as np

from neuroroute.router.features import FeatureBuilder, signals


class Router(Protocol):
    async def predict(self, query: str, is_audio: bool = False) -> dict[str, float]: ...


class ConstantModel:
    """For a route whose training labels are all one class."""

    def __init__(self, p: float):
        self.p = p

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return np.column_stack([np.full(len(X), 1 - self.p), np.full(len(X), self.p)])


@dataclass
class RouterBundle:
    """What is saved to router_v1.joblib."""

    routes: list[str]
    models: dict[str, Any]
    uses_embedding: bool
    kind: str  # "logreg" | "xgboost" | "knn"
    metrics: dict[str, Any] = field(default_factory=dict)

    def predict_matrix(self, X: np.ndarray) -> np.ndarray:
        return np.column_stack([self.models[r].predict_proba(X)[:, 1] for r in self.routes])

    def save(self, path: Path | str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path, compress=("zlib", 3))  # tree models shrink about 5x

    @staticmethod
    def load(path: Path | str) -> RouterBundle:
        return joblib.load(path)


class LearnedRouter:
    def __init__(self, bundle: RouterBundle, features: FeatureBuilder):
        if bundle.uses_embedding and not features.uses_embedding:
            raise ValueError("router was trained with embeddings; pass an embedder")
        self.bundle = bundle
        self.features = features

    def predict_sync(self, query: str, is_audio: bool = False) -> dict[str, float]:
        X = self.features.build([query], [is_audio])
        p = self.bundle.predict_matrix(X)[0]
        return {r: float(v) for r, v in zip(self.bundle.routes, p, strict=True)}

    async def predict(self, query: str, is_audio: bool = False) -> dict[str, float]:
        return await asyncio.to_thread(self.predict_sync, query, is_audio)


class HeuristicRouter:
    """Used before a router is trained, so the API works on Day 1. Rules on the same
    signals the learned router sees; never used for benchmark numbers."""

    def __init__(self, routes: list[str]):
        self.routes = routes

    async def predict(self, query: str, is_audio: bool = False) -> dict[str, float]:
        s = dict(
            zip(
                [
                    "len",
                    "words",
                    "digits",
                    "nums",
                    "ops",
                    "time",
                    "doc",
                    "math",
                    "wh",
                    "sent",
                    "audio",
                ],
                signals(query, is_audio),
                strict=True,
            )
        )
        p = dict.fromkeys(self.routes, 0.4)
        p["small"] = 0.72 if s["words"] < np.log1p(18) else 0.5
        p["large"] = 0.75
        p["large_rag"] = 0.8
        if s["nums"] >= 0.2 and s["math"] > 0:
            p["small_math"], p["small"] = 0.85, 0.45
        if s["time"] > 0:
            p["small_web"], p["small"], p["large"], p["large_rag"] = 0.82, 0.3, 0.4, 0.4
        if s["doc"] > 0:
            p["small_rag"], p["small"] = 0.84, 0.35
        return {r: float(p.get(r, 0.4)) for r in self.routes}
