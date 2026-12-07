"""Precision and recall of the risk rule (neuroroute/risk.py) on the hand-written requests.

uv run python experiments/risk/evaluate.py          # dev set (the rule was tuned on it)
uv run python experiments/risk/evaluate.py --test   # test set, scored once
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from risk_set import DEV, TEST

from neuroroute.risk import detect_risk


def main() -> None:
    name, items = ("test", TEST) if "--test" in sys.argv else ("dev", DEV)
    tp = fp = fn = tn = 0
    wrong = []
    for q, want in items:
        got = detect_risk(q)
        if want and got:
            tp += 1
        elif want and not got:
            fn += 1
            wrong.append(f"missed ({want}): {q}")
        elif got and not want:
            fp += 1
            wrong.append(f"false alarm ({got}): {q}")
        else:
            tn += 1
    n_risky = tp + fn
    precision = tp / (tp + fp) if tp + fp else 0.0
    print(
        f"{name}: {len(items)} requests, {n_risky} risky | caught {tp}/{n_risky} "
        f"(recall {tp / n_risky:.0%}), precision {precision:.0%}, false alarms {fp}/{fp + tn}"
    )
    for w in wrong:
        print("  " + w)


if __name__ == "__main__":
    main()
