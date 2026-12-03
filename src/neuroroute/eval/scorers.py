"""One scorer per category. Headline numbers use the exact-match categories."""

from __future__ import annotations

from collections import Counter

from neuroroute.answers import extract_number, normalize

DOC_F1_THRESHOLD = 0.67
# A document answer that contains a gold span whole also counts when it stays this short:
# "He reneged on the surrender terms." for gold "reneged" has token F1 0.33 but is right.
# The cap stops a long list of guesses from passing because one of them matches.
DOC_CONTAINS_MAX_WORDS = 10


def exact_match(pred: str, golds: list[str]) -> bool:
    p = normalize(pred)
    return any(p == normalize(g) for g in golds if g)


def lenient_match(pred: str, golds: list[str]) -> bool:
    """Exact match, or a gold alias appears whole in a short prediction
    ('Paris, France' for 'Paris'). Long answers that merely mention it do not count."""
    if exact_match(pred, golds):
        return True
    p = normalize(pred)
    pw = p.split()
    for g in golds:
        gn = normalize(g)
        if gn and f" {gn} " in f" {p} " and len(pw) <= len(gn.split()) + 3:
            return True
    return False


def contains_gold(pred: str, golds: list[str], max_words: int) -> bool:
    """A gold span appears whole in a prediction of at most max_words words."""
    p = normalize(pred)
    if not p or len(p.split()) > max_words:
        return False
    return any(normalize(g) and f" {normalize(g)} " in f" {p} " for g in golds)


def token_f1(pred: str, gold: str) -> float:
    p, g = normalize(pred).split(), normalize(gold).split()
    if not p or not g:
        return float(p == g)
    common = Counter(p) & Counter(g)
    same = sum(common.values())
    if same == 0:
        return 0.0
    precision, recall = same / len(p), same / len(g)
    return 2 * precision * recall / (precision + recall)


def numeric_match(pred: str, gold: str | float) -> bool:
    p = extract_number(pred)
    g = gold if isinstance(gold, float | int) else extract_number(str(gold))
    if p is None or g is None:
        return False
    # Absolute tolerance for float noise only: a relative one let 1000001 match 1000000.
    return abs(p - g) <= 1e-6 + 1e-12 * abs(g)


def score(category: str, pred: str, gold) -> dict:
    """Returns {"correct": bool, ...extra metrics}."""
    golds = gold if isinstance(gold, list) else [gold]
    if category == "fact":
        return {"correct": lenient_match(pred, golds), "em": exact_match(pred, golds)}
    if category == "math":
        return {"correct": numeric_match(pred, golds[0])}
    if category == "doc":
        f1 = max((token_f1(pred, g) for g in golds), default=0.0)
        em = exact_match(pred, golds)
        contains = contains_gold(pred, golds, DOC_CONTAINS_MAX_WORDS)
        return {
            "correct": em or f1 >= DOC_F1_THRESHOLD or contains,
            "em": em,
            "f1": round(f1, 3),
            "contains": contains,
        }
    if category == "current":
        p = f" {normalize(pred)} "
        return {"correct": any(f" {normalize(g)} " in p for g in golds if g)}
    raise ValueError(f"unknown category {category}")
