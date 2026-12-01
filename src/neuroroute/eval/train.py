"""Router training on the train split, model choice and calibration on validation."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from neuroroute.router.features import FeatureBuilder
from neuroroute.router.knn import fit_knn
from neuroroute.router.model import ConstantModel, RouterBundle
from neuroroute.router.policy import choose_route


def label_matrix(
    items: list[dict], table: dict, routes: list[str], field: str = "correct_majority"
) -> np.ndarray:
    return np.array(
        [
            [float(table.get(it["id"], {}).get(r, {}).get(field, False)) for r in routes]
            for it in items
        ]
    )


def cost_matrix(items: list[dict], table: dict, routes: list[str]) -> np.ndarray:
    return np.array(
        [[table.get(it["id"], {}).get(r, {}).get("cost_usd", 0.0) for r in routes] for it in items]
    )


def _fit_one(kind: str, X: np.ndarray, y: np.ndarray, seed: int = 0):
    if y.min() == y.max():
        return ConstantModel(float(y.mean()))
    if kind == "logreg":
        return make_pipeline(
            StandardScaler(), LogisticRegression(C=0.5, max_iter=2000, class_weight="balanced")
        ).fit(X, y)
    if kind == "xgboost":
        from xgboost import XGBClassifier

        return XGBClassifier(
            n_estimators=200,
            max_depth=3,
            learning_rate=0.08,
            subsample=0.9,
            colsample_bytree=0.5,
            eval_metric="logloss",
            random_state=seed,
        ).fit(X, y)
    raise ValueError(kind)


def fit_router(
    kind: str, X: np.ndarray, Y: np.ndarray, routes: list[str], uses_embedding: bool
) -> RouterBundle:
    if kind == "knn":
        models = fit_knn(X, Y, routes)
    else:
        models = {r: _fit_one(kind, X, Y[:, j]) for j, r in enumerate(routes)}
    return RouterBundle(routes=routes, models=models, uses_embedding=uses_embedding, kind=kind)


def simulate_policy(
    P: np.ndarray, Y: np.ndarray, C: np.ndarray, routes: list[str], tau: float
) -> dict:
    """Router-only (rung 0) accuracy and cost from oracle lookups."""
    picks = [
        routes.index(choose_route(dict(zip(routes, p, strict=True)), routes, tau)[0]) for p in P
    ]
    rows = np.arange(len(P))
    return {
        "accuracy": float(Y[rows, picks].mean()),
        "avg_cost_usd": float(C[rows, picks].mean()),
        "large_rate": float(np.mean([routes[k].startswith("large") for k in picks])),
    }


def evaluate_bundle(bundle: RouterBundle, X: np.ndarray, Y: np.ndarray) -> dict:
    P = bundle.predict_matrix(X)
    per_route = {}
    for j, r in enumerate(bundle.routes):
        y, p = Y[:, j], P[:, j]
        auc = float(roc_auc_score(y, p)) if 0 < y.mean() < 1 else None
        per_route[r] = {
            "brier": float(brier_score_loss(y, p)),
            "auc": auc,
            "base_rate": float(y.mean()),
        }
    return {
        "mean_brier": float(np.mean([v["brier"] for v in per_route.values()])),
        "per_route": per_route,
    }


def train_all(train_items, val_items, table, routes, features: FeatureBuilder):
    Xtr = features.build(
        [q["query"] for q in train_items], [q.get("input") == "audio" for q in train_items]
    )
    Xva = features.build(
        [q["query"] for q in val_items], [q.get("input") == "audio" for q in val_items]
    )
    Ytr, Yva = label_matrix(train_items, table, routes), label_matrix(val_items, table, routes)
    results = {}
    for kind in ("logreg", "xgboost", "knn"):
        b = fit_router(kind, Xtr, Ytr, routes, features.uses_embedding)
        b.metrics = {
            "validation": evaluate_bundle(b, Xva, Yva),
            "n_train": len(Xtr),
            "n_val": len(Xva),
        }
        results[kind] = b
    return results, (Xtr, Ytr, Xva, Yva)
