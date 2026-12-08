""" "Why this route": the practice questions closest to a new one, and the routes that answered
each of them correctly in the oracle run (every practice question through every route).

The router is not a nearest-neighbour model (router v3 is ExtraTrees over the same embedding
and 11 signals), so this is an explanation by example: the evidence the router learned from,
not the computation it made. It costs one embedding (cached for a question just routed) and a
dot product over 1,150 vectors: no model call.

The index is built offline by scripts/build_similar.py into models/similar_v1.npz.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np

from neuroroute.logs import log


class SimilarQuestions:
    def __init__(
        self,
        embed: Callable[[list[str]], np.ndarray],
        questions: list[str],
        vectors: np.ndarray,
        correct: np.ndarray,
        routes: list[str],
        categories: list[str] | None = None,
    ):
        if len(questions) != len(vectors) or correct.shape != (len(questions), len(routes)):
            raise ValueError("questions, vectors and the correct matrix do not line up")
        self.embed = embed
        self.questions = questions
        v = np.asarray(vectors, dtype=np.float32)
        self.vectors = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
        self.correct = correct.astype(bool)
        self.routes = routes
        self.categories = categories or [""] * len(questions)

    @classmethod
    def load(
        cls, path: str | Path, embed: Callable[[list[str]], np.ndarray]
    ) -> SimilarQuestions | None:
        p = Path(path)
        if not p.exists():
            log.warning("similar_questions_missing", path=str(p))
            return None
        with np.load(p, allow_pickle=False) as z:
            return cls(
                embed,
                [str(q) for q in z["questions"]],
                z["vectors"],
                z["correct"],
                [str(r) for r in z["routes"]],
                [str(c) for c in z["categories"]],
            )

    def nearest(self, query: str, k: int = 3) -> list[dict]:
        """The k closest practice questions: text, similarity, kind, and the routes that got
        each right (in route order)."""
        v = np.asarray(self.embed([query])[0], dtype=np.float32)
        v = v / max(float(np.linalg.norm(v)), 1e-12)
        sims = self.vectors @ v
        k = min(k, len(sims))
        top = np.argpartition(-sims, k - 1)[:k]
        top = top[np.argsort(-sims[top])]
        return [
            {
                "question": self.questions[i],
                "similarity": round(float(sims[i]), 3),
                "kind": self.categories[i],
                "right": [r for r, ok in zip(self.routes, self.correct[i], strict=True) if ok],
            }
            for i in top
        ]
