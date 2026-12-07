"""Router training on the train split, model choice and calibration on validation."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from neuroroute.router.features import SIGNAL_NAMES, FeatureBuilder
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
    if kind == "extratrees":
        from sklearn.calibration import CalibratedClassifierCV
        from sklearn.ensemble import ExtraTreesClassifier

        trees = ExtraTreesClassifier(
            n_estimators=300, min_samples_leaf=3, max_features="sqrt", random_state=seed, n_jobs=-1
        )
        # Platt scaling fitted on internal folds; ensemble=False keeps one calibrated model
        model = CalibratedClassifierCV(trees, method="sigmoid", cv=4, ensemble=False).fit(X, y)
        # Trained in parallel, but the live router scores one question at a time, where
        # starting threads costs more than it saves (about 240 ms against 60 ms).
        for cc in model.calibrated_classifiers_:
            cc.estimator.n_jobs = 1
        return model
    raise ValueError(kind)


def fit_router(
    kind: str, X: np.ndarray, Y: np.ndarray, routes: list[str], uses_embedding: bool
) -> RouterBundle:
    if kind == "knn":
        models = fit_knn(X, Y, routes)
    elif kind == "knn_emb":  # embedding-only, k = 30, distance-weighted (see router/knn.py)
        models = fit_knn(X, Y, routes, k=30, n_cols=X.shape[1] - len(SIGNAL_NAMES), weighted=True)
    else:
        models = {r: _fit_one(kind, X, Y[:, j]) for j, r in enumerate(routes)}
    return RouterBundle(routes=routes, models=models, uses_embedding=uses_embedding, kind=kind)


def fit_router_partial(
    kind: str, X: np.ndarray, Y: np.ndarray, routes: list[str], uses_embedding: bool
) -> RouterBundle:
    """Like fit_router, with some labels missing (NaN): each route's model learns from the
    rows that have a label for it. A user's verdict labels one route only, the one that
    answered."""
    models = {}
    for j, r in enumerate(routes):
        has = ~np.isnan(Y[:, j])
        models[r] = _fit_one(kind, X[has], Y[has, j])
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


def assign_folds(items: list[dict], k: int = 5, seed: int = 7) -> np.ndarray:
    """Fold number per item, stratified by category so every fold has each kind of question."""
    import random

    rng = random.Random(seed)
    folds = np.zeros(len(items), int)
    for cat in sorted({q["category"] for q in items}):
        idx = [i for i, q in enumerate(items) if q["category"] == cat]
        rng.shuffle(idx)
        for n, i in enumerate(idx):
            folds[i] = n % k
    return folds


def oof_predictions(
    kind: str, X: np.ndarray, Y: np.ndarray, folds: np.ndarray, routes: list[str]
) -> np.ndarray:
    """Out-of-fold P(success): each item is scored by a router that never saw it."""
    P = np.zeros((len(X), len(routes)))
    for f in sorted(set(folds.tolist())):
        tr, te = folds != f, folds == f
        P[te] = fit_router(kind, X[tr], Y[tr], routes, True).predict_matrix(X[te])
    return P


def pick_tau(
    P: np.ndarray,
    Y: np.ndarray,
    C: np.ndarray,
    routes: list[str],
    fixed_accuracy: float,
    taus: list[float],
    slack: float = 0.01,
) -> tuple[float, dict, list[tuple[float, dict]]]:
    """The cheapest τ whose router-only accuracy stays within `slack` of the fixed pipeline;
    if none does, the most accurate τ. Returns (τ, its result, the whole curve)."""
    curve = [(t, simulate_policy(P, Y, C, routes, t)) for t in taus]
    ok = [(t, s) for t, s in curve if s["accuracy"] >= fixed_accuracy - slack]
    if ok:
        t, s = min(ok, key=lambda x: (x[1]["avg_cost_usd"], -x[0]))
    else:
        t, s = max(curve, key=lambda x: (x[1]["accuracy"], -x[1]["avg_cost_usd"]))
    return t, s, curve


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
