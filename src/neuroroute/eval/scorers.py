"""One scorer per category. Headline numbers use the exact-match categories."""

from __future__ import annotations

from collections import Counter

from neuroroute.answers import extract_number, normalize

DOC_F1_THRESHOLD = 0.67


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
    return abs(p - g) <= 1e-6 * max(1.0, abs(g))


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
        return {"correct": em or f1 >= DOC_F1_THRESHOLD, "em": em, "f1": round(f1, 3)}
    if category == "current":
        p = f" {normalize(pred)} "
        return {"correct": any(f" {normalize(g)} " in p for g in golds if g)}
    raise ValueError(f"unknown category {category}")
