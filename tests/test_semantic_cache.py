"""Semantic cache: reworded repeats reuse an answer; different numbers, negation or a low
similarity never do."""

import numpy as np
import pytest

from neuroroute.cache import MemoryCache
from neuroroute.semantic_cache import SemanticIndex, guards_pass, numbers_in
from tests.conftest import make_engine

# Fake embeddings: questions in the same group point the same way (similarity 1), others are
# orthogonal (similarity 0). The real threshold comes from experiments/semantic_cache.
GROUPS = {
    "france": ["What is the capital of France?", "Which city is the capital of France?"],
    "germany": ["What is the capital of Germany?"],
    "pct": ["What is 15% of 240?", "What is 18% of 240?", "Calculate 15% of 240"],
    "pluto": ["Is Pluto a planet?", "Is Pluto not a planet?"],
}


def fake_embed(texts):
    out = []
    for t in texts:
        g = next(i for i, qs in enumerate(GROUPS.values()) if t in qs)
        v = np.zeros(8, dtype=np.float32)
        v[g] = 1.0
        out.append(v)
    return np.stack(out)


@pytest.mark.parametrize(
    ("a", "b", "ok"),
    [
        ("What is 15% of 240?", "Calculate 15% of 240", True),
        ("What is 15% of 240?", "What is 18% of 240?", False),
        ("Add 1,000 and 5", "add 1000 and 5", True),
        ("Is Pluto a planet?", "Is Pluto not a planet?", False),
        ("Who won?", "Who didn't win?", False),
    ],
)
def test_guards(a, b, ok):
    assert guards_pass(a, b) is ok


def test_numbers_are_read_in_order():
    assert numbers_in("From 2023 to 1,500") == ("2023", "1500")


def test_index_finds_a_rewording_and_nothing_below_the_threshold():
    idx = SemanticIndex(fake_embed, threshold=0.94)
    idx.add("What is the capital of France?", "auto")
    assert idx.nearest("Which city is the capital of France?", "auto") == (
        "What is the capital of France?",
        1.0,
    )
    assert idx.nearest("What is the capital of Germany?", "auto") is None
    assert idx.nearest("Which city is the capital of France?", "auto@economy") is None  # mode
    idx.remove("What is the capital of France?", "auto")
    assert idx.nearest("Which city is the capital of France?", "auto") is None


async def test_engine_serves_a_reworded_repeat_from_the_cache(cfg, gateway):
    eng = make_engine(cfg, gateway, cache=MemoryCache(), semantic=SemanticIndex(fake_embed, 0.94))
    first = await eng.answer("What is the capital of France?", "auto")
    again = await eng.answer("Which city is the capital of France?", "auto")
    assert again.cached and again.answer == first.answer and again.cost_usd == 0
    assert "similar question already answered" in again.reason
    step = next(s for s in again.steps if s["name"] == "semantic cache hit")
    assert step["detail"]["similar_to"] == "What is the capital of France?"
    assert not (await eng.answer("What is the capital of Germany?", "auto")).cached


async def test_engine_never_reuses_an_answer_across_different_numbers(cfg, gateway):
    eng = make_engine(cfg, gateway, cache=MemoryCache(), semantic=SemanticIndex(fake_embed, 0.94))
    await eng.answer("What is 15% of 240?", "auto")
    assert not (await eng.answer("What is 18% of 240?", "auto")).cached
    assert (await eng.answer("Calculate 15% of 240", "auto")).cached


async def test_a_wrong_answer_is_forgotten_by_the_semantic_index_too(cfg, gateway):
    eng = make_engine(cfg, gateway, cache=MemoryCache(), semantic=SemanticIndex(fake_embed, 0.94))
    await eng.answer("What is the capital of France?", "auto")
    assert await eng.forget("What is the capital of France?", "auto")
    assert not (await eng.answer("Which city is the capital of France?", "auto")).cached
