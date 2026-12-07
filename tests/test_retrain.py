"""The feedback retraining script: labels it accepts, partial-label fitting, and the
keep-only-if-not-worse rule."""

import importlib.util
from pathlib import Path

import numpy as np

from neuroroute.eval.train import fit_router_partial

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("retrain", ROOT / "scripts/retrain_router.py")
retrain = importlib.util.module_from_spec(spec)
spec.loader.exec_module(retrain)

ROUTES = ["small", "small_rag", "large"]


def test_only_usable_labels_count_and_the_newest_verdict_wins():
    rows = [  # newest first, as GET /v1/feedback returns them
        {"router_label": {"query": "Q1", "route": "small", "correct": False, "is_audio": False}},
        {"router_label": {"query": "q1", "route": "small", "correct": True, "is_audio": False}},
        {"router_label": None},  # a cached or escalated answer
        {
            "router_label": {
                "query": "Q2",
                "route": "top_rag_web",
                "correct": True,
                "is_audio": False,
            }
        },
    ]
    labels = retrain.feedback_labels(rows, ROUTES)
    assert len(labels) == 1 and labels[0]["correct"] is False


def test_each_route_learns_only_from_rows_labelled_for_it():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 4))
    Y = np.full((40, 3), np.nan)
    Y[:30, 0] = (X[:30, 0] > 0).astype(float)  # small: 30 labels
    Y[:, 1] = (X[:, 1] > 0).astype(float)  # small_rag: all
    Y[30:, 2] = 1.0  # large: 10 labels, all right
    b = fit_router_partial("logreg", X, Y, ROUTES, False)
    P = b.predict_matrix(X)
    assert P.shape == (40, 3) and np.all((P >= 0) & (P <= 1))
    assert np.allclose(P[:, 2], 1.0)  # one label value: a constant model


def test_kept_only_if_no_less_accurate_and_not_much_dearer():
    cur = {"accuracy": 0.90, "model_usd": 0.000200}
    assert retrain.decide(cur, {"accuracy": 0.90, "model_usd": 0.000209})[0]
    assert not retrain.decide(cur, {"accuracy": 0.89, "model_usd": 0.000100})[0]
    assert not retrain.decide(cur, {"accuracy": 0.95, "model_usd": 0.000220})[0]
