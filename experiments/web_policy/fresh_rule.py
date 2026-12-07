"""How often does each freshness rule fire on questions that need a web search (current events)
and on those that do not (every other practice and held-out question)? Text only, no calls."""

import json
import re
from pathlib import Path

from neuroroute.router.features import is_time_sensitive

STRICT = re.compile(
    r"\b(today|tonight|yesterday|this (week|month|year)|right now|latest|most recent|"
    r"breaking|so far this|as of (today|now)|currently)\b",
    re.I,
)

qs = [json.loads(x) for x in Path("data/queries.jsonl").read_text(encoding="utf-8").splitlines() if x]
cur = [q for q in qs if q["category"] == "current"]
other = [q for q in qs if q["category"] != "current"]
for name, rule in (("broad (features.is_time_sensitive)", is_time_sensitive), ("strict", lambda s: bool(STRICT.search(s)))):
    tp = sum(rule(q["query"]) for q in cur)
    fp = [q["query"] for q in other if rule(q["query"])]
    print(f"{name:36s} fires on {tp}/{len(cur)} current-events, {len(fp)}/{len(other)} others")
    for s in fp[:6]:
        print("    e.g.", s[:100])
