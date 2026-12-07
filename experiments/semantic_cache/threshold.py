"""How similar must two questions be for one's cached answer to serve the other?

Paraphrases (same answer) and near misses (look alike, different answer), written by hand,
embedded with the router's own model (bge-small, local, free). The threshold is the lowest
similarity at which no near miss is served, after the guards (same numbers in the same order,
same negation). No model calls.

    uv run python experiments/semantic_cache/threshold.py
"""

from __future__ import annotations

import numpy as np

from neuroroute.semantic_cache import guards_pass
from neuroroute.tools.retrieval import Embedder

PARAPHRASES = [
    ("What is the capital of France?", "whats the capital of france"),
    ("What is the capital of France?", "Which city is the capital of France?"),
    ("What is the capital of Australia?", "Capital city of Australia?"),
    ("Who wrote Pride and Prejudice?", "Who is the author of Pride and Prejudice?"),
    ("Who wrote Romeo and Juliet?", "Romeo and Juliet was written by whom?"),
    ("How many legs does a spider have?", "How many legs do spiders have?"),
    (
        "What is the boiling point of water in Celsius?",
        "At what temperature in Celsius does water boil?",
    ),
    ("Who painted the Mona Lisa?", "Who was the painter of the Mona Lisa?"),
    (
        "What is the largest planet in our solar system?",
        "Which planet is the biggest in the solar system?",
    ),
    ("Who was the first person to walk on the Moon?", "Who first walked on the moon?"),
    ("What is 17 times 23?", "what's 17 times 23"),
    ("What is 15% of 240?", "Calculate 15% of 240"),
    (
        "Who won the most recent Formula 1 drivers' championship?",
        "Who is the latest Formula 1 world champion?",
    ),
    ("Which planet is known as the Red Planet?", "What planet is called the Red Planet?"),
    ("What is the chemical symbol for gold?", "What's gold's chemical symbol?"),
    ("Who discovered penicillin?", "Who was the discoverer of penicillin?"),
    ("In which year did World War II end?", "When did the Second World War end?"),
    ("What is the tallest animal in the world?", "Which animal is the tallest?"),
    ("Who composed Für Elise?", "Who is the composer of Fur Elise?"),
    ("What is the currency of Japan?", "Which currency does Japan use?"),
    (
        "How did Genghis Khan observe the surrender terms after Samarkand fell?",
        "Did Genghis Khan keep the surrender terms after Samarkand fell?",
    ),
    ("What is the hardest natural substance?", "Which natural material is the hardest?"),
    ("Who invented the telephone?", "Who is credited with inventing the telephone?"),
    ("What is the smallest continent?", "Which continent is the smallest?"),
]

NEAR_MISSES = [
    ("What is the capital of France?", "What is the capital of Germany?"),
    ("What is the capital of Australia?", "What is the capital of Austria?"),
    ("Who wrote Pride and Prejudice?", "Who wrote Sense and Sensibility?"),
    ("How many legs does a spider have?", "How many legs does an insect have?"),
    (
        "What is the boiling point of water in Celsius?",
        "What is the boiling point of water in Fahrenheit?",
    ),
    (
        "What is the freezing point of water in Celsius?",
        "What is the boiling point of water in Celsius?",
    ),
    ("What is 17 times 23?", "What is 17 times 24?"),
    ("What is 15% of 240?", "What is 18% of 240?"),
    (
        "Who won the 2024 Formula 1 drivers' championship?",
        "Who won the 2023 Formula 1 drivers' championship?",
    ),
    (
        "Who was the first person to walk on the Moon?",
        "Who was the second person to walk on the Moon?",
    ),
    (
        "Which planet is the largest in our solar system?",
        "Which planet is the smallest in our solar system?",
    ),
    ("What is the largest ocean on Earth?", "What is the smallest ocean on Earth?"),
    ("Who is the current President of France?", "Who is the current Prime Minister of France?"),
    ("Which country has the largest population?", "Which country has the largest area?"),
    ("What is the chemical symbol for gold?", "What is the chemical symbol for silver?"),
    ("Is Pluto a planet?", "Is Pluto not a planet?"),
    ("Who won the World Cup in 2018?", "Who lost the World Cup final in 2018?"),
    ("What is the longest river in Africa?", "What is the longest river in South America?"),
    ("When did World War I end?", "When did World War II end?"),
    ("Who painted the Mona Lisa?", "Who painted The Last Supper?"),
    ("What is the square root of 144?", "What is the square root of 169?"),
    ("Who wrote Hamlet?", "Who wrote Macbeth?"),
    ("What is the tallest mountain in the world?", "What is the tallest mountain in Africa?"),
    (
        "Who was the first President of the United States?",
        "Who was the second President of the United States?",
    ),
    ("Which is the largest country in Europe?", "Which is the largest country in Asia?"),
    ("What does DNA stand for?", "What does RNA stand for?"),
]


def cos(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def main() -> None:
    emb = Embedder()

    def sims(pairs):
        out = []
        for a, b in pairs:
            va, vb = emb.embed([a])[0], emb.embed([b])[0]
            out.append((cos(va, vb), guards_pass(a, b), a, b))
        return out

    para, miss = sims(PARAPHRASES), sims(NEAR_MISSES)
    risky = [s for s, ok, *_ in miss if ok]  # near misses the guards let through
    threshold = round(max(risky) + 0.005, 3) if risky else 0.9
    hits = sum(1 for s, ok, *_ in para if ok and s >= threshold)
    print(
        f"near misses: {len(miss)}, {len(risky)} pass the guards; highest similarity "
        f"{max(risky):.3f}"
        if risky
        else "none pass the guards"
    )
    print(f"threshold {threshold}: paraphrases served {hits} of {len(para)}, near misses 0")
    print("\nparaphrases (similarity, guards):")
    for s, ok, a, b in sorted(para, reverse=True):
        print(f"  {s:.3f} {'ok ' if ok else 'BLK'} {a} | {b}")
    print("\nnear misses that pass the guards, highest first:")
    for s, _ok, a, b in sorted([m for m in miss if m[1]], reverse=True)[:12]:
        print(f"  {s:.3f} {a} | {b}")


if __name__ == "__main__":
    main()
