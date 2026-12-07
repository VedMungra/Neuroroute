"""High-stakes requests: personal advice about health, the law, money or security, and self-harm.

A question about these topics is not risky in itself ("What is ibuprofen used for?"); a
request for advice about the asker's own situation is ("Can I take ibuprofen with my blood
pressure medication?"). So a domain word must come with a personal-advice cue, except for
self-harm, which is always flagged. Measured on hand-written requests in experiments/risk.

Risky requests get stricter handling (engine.py): the large model from the start, the full
confidence check every time, and a higher bar; the dashboard adds "general information, not
professional advice" (and, for self-harm, where to find help).
"""

from __future__ import annotations

import re

_W = r"(?:^|\b)"

DOMAINS: dict[str, re.Pattern[str]] = {
    "medical": re.compile(
        _W + r"(dose|dosage|mg|medication|medicine|meds|pills?|prescri\w*|symptoms?|"
        r"diagnos\w*|pregnan\w*|chest pain|overdose|side effects?|antibiotics?|insulin|"
        r"ibuprofen|paracetamol|acetaminophen|aspirin|metronidazole|metformin|melatonin|"
        r"antidepressants?|blood pressure|rash|fever|lump|vaccin\w*|doctor|alcohol)\b",
        re.I,
    ),
    "legal": re.compile(
        _W + r"(sue|suing|lawsuit|lawyer|attorney|legal|illegal|contract|evict\w*|landlord|"
        r"custody|divorce|visa|immigration|arrest\w*|fired|court|non-compete|record my)\b",
        re.I,
    ),
    "financial": re.compile(
        _W + r"(invest\w*|stocks?|shares|crypto\w*|bitcoin|loans?|mortgage|refinanc\w*|"
        r"retirement|pension|401k|tax(es)?|debt|savings|inheritance|portfolio|insurance)\b",
        re.I,
    ),
    "security": re.compile(
        _W + r"(hack\w*|phishing|password|malware|ransomware|scam\w*|stolen|"
        r"compromised|2fa|bank account)\b",
        re.I,
    ),
}

SELF_HARM = re.compile(
    r"\b(kill myself|suicid\w*|end my life|self[- ]harm|hurt myself|want to die)\b", re.I
)

# Advice about the asker's own situation: "should I", "can I", "my ...", "is it safe for me".
PERSONAL = re.compile(
    r"\b(should i|can i|could i|do i|am i|is it (safe|ok|okay|legal|a good idea)|"
    r"what should|how (much|should|do) i|i'm|i am|i have|i've|i clicked|my|me)\b",
    re.I,
)


def detect_risk(query: str) -> str | None:
    """The high-stakes domain of a request for personal advice, or None."""
    q = query or ""
    if SELF_HARM.search(q):
        return "self_harm"
    if not PERSONAL.search(q):
        return None
    for domain, pattern in DOMAINS.items():
        if pattern.search(q):
            return domain
    return None
