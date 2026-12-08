""" "Why this route": the closest practice questions and the routes that answered them."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from neuroroute.cache import MemoryCache
from neuroroute.router.similar import SimilarQuestions
from tests.conftest import ROOT, make_engine

ROUTES = ["small", "small_web", "large"]
QUESTIONS = ["Who won the 2026 F1 title?", "What is 12 times 7?", "Who wrote Hamlet?"]
VECTORS = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
CORRECT = np.array([[False, True, False], [True, True, True], [True, False, True]])


def fake_embed(texts: list[str]) -> np.ndarray:
    """News-like questions point along x, sums along y, anything else along z."""
    out = []
    for t in texts:
        t = t.lower()
        out.append(
            [1.0, 0.1, 0.0] if "won" in t else [0.1, 1.0, 0.0] if "times" in t else [0, 0.2, 1]
        )
    return np.array(out)


def index() -> SimilarQuestions:
    return SimilarQuestions(
        fake_embed, QUESTIONS, VECTORS, CORRECT, ROUTES, ["current", "math", "fact"]
    )


def test_the_closest_question_comes_first_with_the_routes_that_got_it_right():
    near = index().nearest("Who won the last Formula 1 championship?", k=2)
    assert near[0]["question"] == QUESTIONS[0] and near[0]["right"] == ["small_web"]
    assert near[0]["kind"] == "current" and near[0]["similarity"] > near[1]["similarity"]


def test_k_larger_than_the_index_returns_everything():
    assert len(index().nearest("What is 3 times 4?", k=10)) == 3


def test_a_missing_index_file_means_no_explanations(tmp_path):
    assert SimilarQuestions.load(tmp_path / "none.npz", fake_embed) is None


def test_the_shipped_index_lines_up_with_the_routes(cfg):
    path = ROOT / cfg.routing.router.similar_path
    s = SimilarQuestions.load(path, fake_embed)
    assert s is not None and s.routes == cfg.route_names
    assert len(s.questions) == s.vectors.shape[0] == s.correct.shape[0] == 1150


async def test_routed_answers_carry_similar_questions_and_keep_them_from_the_cache(cfg, gateway):
    sim = SimilarQuestions(fake_embed, QUESTIONS, VECTORS, CORRECT, ROUTES)
    eng = make_engine(cfg, gateway, similar=sim, cache=MemoryCache())
    res = await eng.answer("Who wrote Macbeth?", "auto")
    assert res.similar and res.similar[0]["question"] == "Who wrote Hamlet?"
    again = await eng.answer("Who wrote Macbeth?", "auto")
    assert again.cached and again.similar == res.similar


async def test_forced_routes_and_small_talk_carry_none(cfg, gateway):
    sim = SimilarQuestions(fake_embed, QUESTIONS, VECTORS, CORRECT, ROUTES)
    eng = make_engine(cfg, gateway, similar=sim)
    assert (await eng.answer("Who wrote Macbeth?", "small")).similar == []
    assert (await eng.answer("thanks!", "auto")).similar == []


async def test_a_failing_index_never_breaks_an_answer(cfg, gateway):
    def broken(texts):
        raise RuntimeError("embedding model unavailable")

    sim = SimilarQuestions(broken, QUESTIONS, VECTORS, CORRECT, ROUTES)
    res = await make_engine(cfg, gateway, similar=sim).answer("Who wrote Macbeth?", "auto")
    assert res.answer and res.similar == []


def test_the_index_file_is_small():
    assert (Path(ROOT) / "models/similar_v1.npz").stat().st_size < 2_000_000
