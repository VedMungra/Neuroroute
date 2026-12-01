"""Router features: the query embedding plus a few cheap, explainable signals."""

from __future__ import annotations

import re

import numpy as np

from neuroroute.tools.retrieval import Embedder

_TIME_WORDS = re.compile(
    r"\b(today|tonight|yesterday|tomorrow|this (week|month|year)|last (week|month)|latest|"
    r"current(ly)?|now|recent(ly)?|so far|as of|20(2[5-9]|3\d)|breaking|newest|just)\b",
    re.I,
)


def is_time_sensitive(query: str) -> bool:
    """True when the question asks about recent events ("latest", "this year", "2026")."""
    return bool(_TIME_WORDS.search(query))


_DOC_CUES = re.compile(
    r"\b(according to|the (passage|document|text|article|context)|in the (text|passage)|"
    r"mentioned|described|stated)\b",
    re.I,
)
_OPERATORS = re.compile(r"[+\-*/×÷%^=]")
_MATH_WORDS = re.compile(
    r"\b(how many|how much|total|sum|each|per|percent|times|twice|half|average|remaining|"
    r"left|cost|price|dollars?|minutes?|hours?|miles?)\b",
    re.I,
)
_WH = re.compile(r"^\s*(who|what|when|where|which|why|how)\b", re.I)

SIGNAL_NAMES = [
    "len_chars_log",
    "n_words_log",
    "n_digits",
    "n_numbers",
    "n_operators",
    "time_words",
    "doc_cues",
    "math_words",
    "wh_question",
    "n_sentences",
    "is_audio",
]


def signals(query: str, is_audio: bool = False) -> np.ndarray:
    q = query or ""
    words = q.split()
    return np.array(
        [
            np.log1p(len(q)),
            np.log1p(len(words)),
            min(sum(ch.isdigit() for ch in q), 30) / 30,
            min(len(re.findall(r"\d+(?:\.\d+)?", q)), 10) / 10,
            min(len(_OPERATORS.findall(q)), 10) / 10,
            min(len(_TIME_WORDS.findall(q)), 3) / 3,
            min(len(_DOC_CUES.findall(q)), 3) / 3,
            min(len(_MATH_WORDS.findall(q)), 6) / 6,
            1.0 if _WH.search(q) else 0.0,
            min(len(re.findall(r"[.!?](\s|$)", q)), 8) / 8,
            1.0 if is_audio else 0.0,
        ],
        dtype=np.float32,
    )


class FeatureBuilder:
    def __init__(self, embedder: Embedder | None):
        self.embedder = embedder

    @property
    def uses_embedding(self) -> bool:
        return self.embedder is not None

    def build(self, queries: list[str], audio: list[bool] | None = None) -> np.ndarray:
        audio = audio or [False] * len(queries)
        sig = np.stack([signals(q, a) for q, a in zip(queries, audio, strict=True)])
        if self.embedder is None:
            return sig
        emb = self.embedder.embed(queries)
        return np.hstack([emb, sig])
