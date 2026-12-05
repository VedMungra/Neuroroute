"""A fairer rule-based scorer: neuroroute.eval.scorers with normalisation fixes.
Each rule can be switched off (RULES) to measure what it adds."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter

from neuroroute.answers import _GROUPED_DIGITS, extract_number, parse_answer, plain

ALL_RULES = frozenset(
    {
        "reparse",  # stored answers re-read with the fixed parser ("X. Answer: X.")
        "hyphen",  # "third-run" -> "third run", not "thirdrun"
        "numbers",  # "three" -> 3, "a million" -> 1000000, "1.6 million" -> 1600000
        "ranges",  # "1960-2000", "between 1960 and 2000", "from 1960 to 2000" -> "1960 to 2000"
        "stem",  # plurals: "exemptions" -> "exemption", "autobahnen" stays
        "f1_two_thirds",  # document F1 cut at 2/3 inclusive (0.67 excluded exactly 2 of 3 words)
        "acronym",  # "AC" <-> "alternating current"
        "fuzzy",  # one-letter spelling variants of names: "Gondorff" / "Gondorf"
        "long_contains",  # gold whole inside a longer answer (up to 15 words)
        "math_scale",  # "$1.45 million" -> 1450000; "10 (4 blue, 6 red)" -> 10
    }
)
# Rejected after reading every answer they flipped: two-thirds F1 passed "2005-2009" for
# "2005-2010" and "Sky Q Router" for "Sky Q Hub"; the spelling rule passed the singer's real name
# for her stage name. They stay available for the ablation only.
REJECTED = frozenset({"f1_two_thirds", "fuzzy"})
DEFAULT_RULES = ALL_RULES - REJECTED
RULES: set[str] = set(DEFAULT_RULES)

_DASHES = "-‐‑‒–—―−"
_NUMTOK = r"\d[\d,]*(?:\.\d+)?(?:st|nd|rd|th|s)?"
_RANGE = re.compile(rf"({_NUMTOK})\s*[{_DASHES}]\s*({_NUMTOK})")
_PUNCT_RE = re.compile(r"[^\w\s\x00]")
_ARTICLES = {"a", "an", "the"}

_UNITS = {
    w: i
    for i, w in enumerate(
        "zero one two three four five six seven eight nine ten eleven twelve thirteen "
        "fourteen fifteen sixteen seventeen eighteen nineteen".split()
    )
}
_TENS = {w: 10 * (i + 2) for i, w in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split())}
_SCALES = {"hundred": 100, "thousand": 1000, "million": 10**6, "billion": 10**9, "trillion": 10**12}


def _num(tok: str) -> float | None:
    try:
        return float(tok)
    except ValueError:
        return None


def _fmt(v: float) -> str:
    return str(int(v)) if float(v).is_integer() else f"{v:g}"


def _fold_numbers(toks: list[str]) -> list[str]:
    """Number words and digit+scale phrases to plain digits."""
    out: list[str] = []
    i = 0
    while i < len(toks):
        t = toks[i]
        # "a hundred", "an million" style: article then a scale word
        if t in ("a", "an") and i + 1 < len(toks) and toks[i + 1] in _SCALES:
            toks = toks[:i] + ["one"] + toks[i + 1 :]
            t = "one"
        d = _num(t)
        if t in _UNITS or t in _TENS or d is not None:
            total, current, j, used_word = 0.0, 0.0, i, False
            while j < len(toks):
                w = toks[j]
                v = _num(w)
                if w in _UNITS:
                    current += _UNITS[w]
                    used_word = True
                elif w in _TENS:
                    current += _TENS[w]
                    used_word = True
                elif w in _SCALES and (current or j > i):
                    scale = _SCALES[w]
                    if scale == 100:
                        current = (current or 1) * 100
                    else:
                        total += (current or 1) * scale
                        current = 0
                    used_word = True
                elif w == "and" and j > i and j + 1 < len(toks) and (
                    toks[j + 1] in _UNITS or toks[j + 1] in _TENS
                ) and used_word:
                    pass
                elif v is not None and j == i:
                    current = v
                else:
                    break
                j += 1
            if j == i:  # nothing consumed
                out.append(t)
                i += 1
                continue
            if not used_word and j == i + 1:  # a lone digit token: keep as written
                out.append(_fmt(current))
            else:
                out.append(_fmt(total + current))
            i = j
            continue
        out.append(t)
        i += 1
    return out


def _stem(t: str) -> str:
    if len(t) <= 3 or any(c.isdigit() for c in t):
        return t
    if t.endswith("ies") and len(t) > 4:
        return t[:-3] + "y"
    if t.endswith("es") and (t[-3] in "sxz" or t[-4:-2] in ("ch", "sh")):
        return t[:-2]
    if t.endswith("s") and not t.endswith(("ss", "us", "is")):
        return t[:-1]
    return t


def fnorm(s: str) -> str:
    s = _GROUPED_DIGITS.sub("", s or "")
    s = unicodedata.normalize("NFKC", s)
    if "ranges" in RULES:
        s = _RANGE.sub(r"\1 to \2", s)
    s = plain(s).lower()
    if "hyphen" in RULES:
        s = re.sub(r"(?<=\w)[-/](?=\w)", " ", s)
        s = s.replace("&", " and ")
    s = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", s)
    s = re.sub(r"(?<=\d)\.(?=\d)", "\x00", s)
    s = _PUNCT_RE.sub("", s).replace("_", "")
    s = "".join(ch for ch in s if not unicodedata.category(ch).startswith("P")).replace("\x00", ".")
    toks = s.split()
    if "numbers" in RULES:
        toks = _fold_numbers(toks)
    if "ranges" in RULES:
        r: list[str] = []
        k = 0
        while k < len(toks):
            if toks[k] in ("between", "from") and k + 3 < len(toks):
                a, mid = toks[k + 1], toks[k + 2]
                if _num(a.rstrip("stndrh")) is not None and mid in ("and", "to"):
                    r += [a, "to"]
                    k += 3
                    continue
            r.append(toks[k])
            k += 1
        toks = r
    toks = [t for t in toks if t not in _ARTICLES]
    if "stem" in RULES:
        toks = [_stem(t) for t in toks]
    return " ".join(toks)


def _f1(p: str, g: str) -> float:
    pt, gt = p.split(), g.split()
    if not pt or not gt:
        return float(pt == gt)
    same = sum((Counter(pt) & Counter(gt)).values())
    if not same:
        return 0.0
    pr, rc = same / len(pt), same / len(gt)
    return 2 * pr * rc / (pr + rc)


_STOP = {"of", "and", "for", "in", "on", "the", "a", "an", "to"}


def _initials(s: str) -> str:
    return "".join(w[0] for w in s.split() if w not in _STOP)


def _acronym(p: str, g: str) -> bool:
    for a, b in ((p, g), (g, p)):
        if len(a.split()) == 1 and 2 <= len(a) <= 6 and len(b.split()) >= 2 and _initials(b) == a:
            return True
    return False


def _one_edit(a: str, b: str) -> bool:
    if abs(len(a) - len(b)) > 1 or a == b:
        return False
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b, strict=True)) == 1
    if len(a) > len(b):
        a, b = b, a
    return any(b[:i] + b[i + 1 :] == a for i in range(len(b)))


def _fuzzy(p: str, g: str) -> bool:
    """Same words but one, and that one a 5+ letter word one letter off ("gondorff")."""
    pt, gt = p.split(), g.split()
    if len(pt) != len(gt) or len(pt) > 4 or any(ch.isdigit() for ch in p + g):
        return False
    diff = [(a, b) for a, b in zip(pt, gt, strict=True) if a != b]
    return len(diff) == 1 and min(map(len, diff[0])) >= 5 and _one_edit(*diff[0])


def _nums(s: str) -> set[str]:
    return {t for t in s.split() if _num(t) is not None}


def _numbers_kept(p: str, g: str) -> bool:
    """Every number in the gold also appears in the answer ("2005 to 2009" is not "2005 to 2010")."""
    return _nums(g) <= _nums(p)


def _contains(p: str, g: str, max_words: int) -> bool:
    return bool(g) and len(p.split()) <= max_words and f" {g} " in f" {p} "


def _math_number(pred: str) -> float | None:
    s = plain(pred)
    if "math_scale" in RULES:
        s = re.sub(r"\([^)]*\)", " ", s)
        m = re.search(r"(-?\$?\d[\d,]*(?:\.\d+)?)\s*(million|billion|thousand)\b", s, re.I)
        if m:
            v = float(m.group(1).replace(",", "").replace("$", ""))
            return v * _SCALES[m.group(2).lower()]
    return extract_number(s)


def score(category: str, pred: str, gold) -> bool:
    """Right under the strict scorer, or under the fixes in RULES."""
    from neuroroute.eval.scorers import score as strict

    if strict(category, pred or "", gold)["correct"]:
        return True
    return _fair(category, pred, gold)


def _fair(category: str, pred: str, gold) -> bool:
    golds = [g for g in (gold if isinstance(gold, list) else [gold]) if g]
    if "reparse" in RULES:
        pred = parse_answer(pred or "")
    if category == "math":
        p = _math_number(pred)
        g = golds[0] if isinstance(golds[0], float | int) else extract_number(str(golds[0]))
        return p is not None and g is not None and abs(p - g) <= 1e-6 + 1e-12 * abs(g)
    p = fnorm(pred)
    gn = [fnorm(str(g)) for g in golds]
    gn = [g for g in gn if g]
    if not p:
        return False
    if category == "current":
        return any(f" {g} " in f" {p} " for g in gn)
    if any(p == g for g in gn):
        return True
    if "acronym" in RULES and any(_acronym(p, g) for g in gn):
        return True
    if "fuzzy" in RULES and any(_fuzzy(p, g) for g in gn):
        return True
    long_cap = 15 if "long_contains" in RULES else None
    if category == "fact":
        for g in gn:
            if _contains(p, g, len(g.split()) + 3):
                return True
            if long_cap and _contains(p, g, long_cap):
                return True
        return False
    if category == "doc":
        thr = 2 / 3 - 1e-9 if "f1_two_thirds" in RULES else 0.67
        ok = [g for g in gn if _numbers_kept(p, g)]
        if max((_f1(p, g) for g in ok), default=0.0) >= thr:
            return True
        return any(_contains(p, g, long_cap or 10) for g in ok)
    raise ValueError(category)
