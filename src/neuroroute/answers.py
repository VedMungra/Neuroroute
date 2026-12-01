"""Parsing and normalising short answers, shared by routes, confidence and scorers."""

from __future__ import annotations

import re
import string
from collections import Counter

_ANSWER_RE = re.compile(r"^\s*[*_#>\s]*answer\s*[*_]*\s*[:：]\s*(.+?)\s*$", re.I | re.M)
_ARTICLES = re.compile(r"\b(a|an|the)\b", re.I)
_NUM_RE = re.compile(r"-?\$?\d[\d,]*(?:\.\d+)?")


def parse_answer(text: str) -> str:
    """The text after the last 'Answer:' line, else the last non-empty line."""
    m = _ANSWER_RE.findall(text or "")
    if m:
        ans = m[-1]
    else:
        lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
        ans = lines[-1] if lines else ""
    return ans.strip().strip("*_`").strip()


def normalize(s: str) -> str:
    """SQuAD-style: lower case, no punctuation, no articles, single spaces."""
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = _ARTICLES.sub(" ", s)
    return " ".join(s.split())


def extract_number(s: str) -> float | None:
    """The last number in a string ('$1,250.50' -> 1250.5)."""
    m = _NUM_RE.findall(s or "")
    if not m:
        return None
    try:
        return float(m[-1].replace(",", "").replace("$", ""))
    except ValueError:
        return None


def canonical(s: str) -> str:
    """Key used to compare samples for agreement: a number if it looks numeric, else text."""
    n = extract_number(s)
    norm = normalize(s)
    if n is not None and len(norm.split()) <= 3:
        return f"#{n:g}"
    return norm


def majority(answers: list[str]) -> tuple[str, float]:
    """(majority answer, agreement share). Agreement is 1.0 for a single answer."""
    if not answers:
        return "", 0.0
    keys = [canonical(a) for a in answers]
    key, count = Counter(keys).most_common(1)[0]
    winner = next(a for a, k in zip(answers, keys, strict=True) if k == key)
    return winner, count / len(answers)
