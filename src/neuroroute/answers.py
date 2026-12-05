"""Parsing and normalising short answers, shared by routes, confidence and scorers."""

from __future__ import annotations

import re
import string
import unicodedata
from collections import Counter

# "Answer:" anywhere, not only at the start of a line: models also write the answer twice on
# one line ("South Carolina is the Palmetto State. Answer: South Carolina.").
_ANSWER_TAG = re.compile(r"\banswer\s*[*_]*\s*[:：]", re.I)
_ARTICLES = re.compile(r"\b(a|an|the)\b", re.I)
_NUM_RE = re.compile(r"-?\$?\d[\d,]*(?:\.\d+)?")

# Models write typographic characters that plain keyboard text does not: narrow no-break or
# thin spaces as thousands separators ("1\u202f986"), non-breaking hyphens, curly quotes,
# dashes, subscripts ("C\u2084"). Without folding them, a correct answer such as
# "mid\u201118th century" fails to match "mid-18th century".
_GROUPED_DIGITS = re.compile(r"(?<=\d)[\u00a0\u2009\u202f](?=\d{3}(?!\d))")
_FOLD = str.maketrans(
    {
        "\u2010": "-",  # hyphen
        "\u2011": "-",  # non-breaking hyphen
        "\u2212": "-",  # minus sign
        "\u2012": " ",  # figure dash, en dash, em dash, bar: separators, not minus signs
        "\u2013": " ",
        "\u2014": " ",
        "\u2015": " ",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
    }
)


def plain(s: str) -> str:
    """Typographic text as plain text: grouped digits joined, NFKC (subscripts, no-break
    spaces), and hyphens, dashes and quotes folded to their keyboard forms."""
    s = _GROUPED_DIGITS.sub("", s or "")
    return unicodedata.normalize("NFKC", s).translate(_FOLD)


def parse_answer(text: str) -> str:
    """What follows the last 'Answer:' on its line, else the last non-empty line."""
    text = text or ""
    ans = ""
    for m in reversed(list(_ANSWER_TAG.finditer(text))):
        ans = text[m.end() :].split("\n", 1)[0].strip().strip("*_`").strip()
        if ans:
            break
    if not ans:
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        ans = lines[-1] if lines else ""
    return ans.strip().strip("*_`").strip()


_PUNCT = set(string.punctuation)


def normalize(s: str) -> str:
    """SQuAD-style: lower case, no punctuation, no articles, single spaces."""
    s = plain(s).lower()
    s = "".join(ch for ch in s if ch not in _PUNCT and not unicodedata.category(ch).startswith("P"))
    s = _ARTICLES.sub(" ", s)
    return " ".join(s.split())


def extract_number(s: str) -> float | None:
    """The last number in a string ('$1,250.50' -> 1250.5)."""
    m = _NUM_RE.findall(plain(s))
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
