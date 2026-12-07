"""Semantic cache: a reworded repeat of a question already answered reuses that answer.

After an exact cache miss, the question is embedded with the router's own model (bge-small,
local, free) and compared with the questions answered before in the same mode and serving
profile. The most similar one is used only if:

- its similarity is at least the threshold, measured so that no hand-written near miss
  ("capital of Austria" for "capital of Australia") was served (experiments/semantic_cache);
- both contain the same numbers in the same order ("17% of 240" never answers "18% of 240");
- both are negated or neither is ("Is Pluto a planet?" against "Is Pluto not a planet?");
- its answer is still in the exact cache (the cache's lifetime applies; nothing is kept twice).

The index lives in this process: it starts empty after a restart and fills again as new
answers are cached, while the answers themselves stay in Redis.
"""

from __future__ import annotations

import re
from collections import OrderedDict

import numpy as np

from neuroroute.answers import plain

_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
_NEGATION = re.compile(
    r"\b(not|no|never|none|isn't|aren't|wasn't|weren't|don't|doesn't|"
    r"didn't|can't|cannot|won't)\b|n't\b",
    re.I,
)


def numbers_in(text: str) -> tuple[str, ...]:
    return tuple(n.replace(",", "") for n in _NUMBER.findall(plain(text)))


def negated(text: str) -> bool:
    return bool(_NEGATION.search(plain(text)))


def guards_pass(a: str, b: str) -> bool:
    """Questions whose numbers or negation differ never share an answer, however similar."""
    return numbers_in(a) == numbers_in(b) and negated(a) == negated(b)


class SemanticIndex:
    """Question vectors per cache mode, newest last, at most `max_items` per mode."""

    def __init__(self, embed, threshold: float, max_items: int = 5000):
        self.embed = embed  # texts -> unit-normalised vectors (Embedder.embed)
        self.threshold = threshold
        self.max = max_items
        self._modes: dict[str, OrderedDict[str, np.ndarray]] = {}

    def _vec(self, query: str) -> np.ndarray:
        v = np.asarray(self.embed([query])[0], dtype=np.float32)
        return v / (np.linalg.norm(v) or 1.0)

    def add(self, query: str, mode: str) -> None:
        entries = self._modes.setdefault(mode, OrderedDict())
        entries.pop(query, None)
        entries[query] = self._vec(query)
        while len(entries) > self.max:
            entries.popitem(last=False)

    def remove(self, query: str, mode: str) -> None:
        self._modes.get(mode, OrderedDict()).pop(query, None)

    def nearest(self, query: str, mode: str) -> tuple[str, float] | None:
        """The most similar earlier question that passes the threshold and the guards."""
        entries = self._modes.get(mode)
        if not entries:
            return None
        names = list(entries)
        sims = np.stack([entries[n] for n in names]) @ self._vec(query)
        for i in np.argsort(-sims):
            if sims[i] < self.threshold:
                return None
            if names[i] != query and guards_pass(query, names[i]):
                return names[i], float(sims[i])
        return None
