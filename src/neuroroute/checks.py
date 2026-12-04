"""A free check of an answer the router was confident about.

The fast path returns one answer without sampling or a verifier. This check costs nothing
(no model call) and catches answers that are plainly not answers: empty, a refusal, or a
how-many/how-much question answered without a number. A failed check escalates the question
up the ladder instead of returning it.
"""

from __future__ import annotations

import re

from neuroroute.answers import extract_number, normalize

_REFUSAL = re.compile(
    r"\b(i (do not|don't|cannot|can't) (know|answer|determine|find)|i'?m not sure|"
    r"(cannot|can't|unable to) (be )?(answer|answered|determine|determined|find|found)|"
    r"(not enough|insufficient|no) information|"
    r"(is|are) not (mentioned|provided|stated|specified|given|available)|"
    r"unknown|n/a)\b",
    re.I,
)
_HOW_MANY = re.compile(r"\bhow (many|much)\b", re.I)
_NUMBER_WORDS = {
    *("zero", "none", "no", "one", "two", "three", "four", "five", "six", "seven", "eight"),
    *("nine", "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen"),
    *("seventeen", "eighteen", "nineteen", "twenty", "thirty", "forty", "fifty", "sixty"),
    *("seventy", "eighty", "ninety", "hundred", "thousand", "million", "billion", "trillion"),
    *("dozen", "once", "twice", "thrice", "half", "quarter", "single", "double", "triple"),
}


# What Whisper tends to "hear" in silence or background noise: it was trained on subtitles.
_SILENCE_PHRASES = {
    "thank you",
    "thank you very much",
    "thanks",
    "thanks for watching",
    "thank you for watching",
    "please subscribe",
    "subscribe",
    "you",
    "bye",
    "okay",
    "ok",
    "so",
}


def heard_nothing(transcript: str) -> bool:
    """True when a transcript holds no question: empty, punctuation only, or only the
    phrases Whisper produces for silence ("Thank you. Thank you.")."""
    rest = re.sub(r"[^a-z' ]+", " ", (transcript or "").lower())
    for phrase in sorted(_SILENCE_PHRASES, key=len, reverse=True):
        rest = re.sub(rf"\b{phrase}\b", " ", rest)
    return not rest.replace("'", "").strip()


def answer_problem(query: str, answer: str) -> str | None:
    """None when the answer looks like an answer; otherwise what is wrong with it."""
    a = (answer or "").strip()
    if not a:
        return "empty answer"
    if _REFUSAL.search(a):
        return "the model did not answer"
    if (
        _HOW_MANY.search(query or "")
        and extract_number(a) is None
        and not (set(normalize(a).split()) & _NUMBER_WORDS)
    ):
        return "no number in the answer to a how-many or how-much question"
    return None
