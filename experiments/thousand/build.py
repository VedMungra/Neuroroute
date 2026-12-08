"""1,000 unseen questions, an equal third each of trivia (TriviaQA), maths (GSM8K) and
document questions (SQuAD v1.1), none used by any earlier split. Written here, not into
data/queries.jsonl, so the live index and the earlier benchmarks are untouched. Document
questions come with their passages (new_passages.jsonl), searched together with the
existing ones, as when the earlier test sets were built.

    HF_HUB_OFFLINE=1 uv run --extra eval python experiments/thousand/build.py
"""

from __future__ import annotations

import random
from collections import Counter
from pathlib import Path

from neuroroute.eval import data as dataset

HERE = Path(__file__).parent
COUNTS = {"fact": 333, "math": 333, "doc": 334}
SEED = 20261208


def main() -> None:
    existing = dataset.read_jsonl(dataset.QUERIES)
    used_ids = {q["id"] for q in existing}
    used_text = {q["query"].strip().lower() for q in existing}
    passages = dataset.read_jsonl(dataset.PASSAGES)
    before = len(passages)
    items = dataset._sample_new(COUNTS, random.Random(SEED), used_ids, passages)  # noqa: S311
    repeats = [q["id"] for q in items if q["query"].strip().lower() in used_text]
    items = [q for q in items if q["id"] not in repeats]
    # Top the trivia back up: TriviaQA words a few questions the same under different ids.
    taken = used_ids | {q["id"] for q in items} | set(repeats)
    seen = used_text | {q["query"].strip().lower() for q in items}
    extra = dataset._sample_new({"fact": 50}, random.Random(SEED + 1), taken, list(passages))  # noqa: S311
    items += [q for q in extra if q["query"].strip().lower() not in seen][: len(repeats)]
    # Interleave the three kinds, so a run stopped early is still balanced.
    by_kind = {k: [q for q in items if q["category"] == k] for k in COUNTS}
    mixed = []
    for i in range(max(len(v) for v in by_kind.values())):
        mixed += [v[i] for v in by_kind.values() if i < len(v)]
    for q in mixed:
        q["split"] = "thousand"
    dataset.write_jsonl(HERE / "questions.jsonl", mixed)
    dataset.write_jsonl(HERE / "new_passages.jsonl", passages[before:])
    print("questions:", len(mixed), dict(Counter(q["category"] for q in mixed)))
    print("dropped as repeats of an earlier question:", len(repeats))
    print("new passages:", len(passages) - before)


if __name__ == "__main__":
    main()
