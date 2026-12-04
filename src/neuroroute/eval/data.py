"""Builds the ~330-query set: TriviaQA, GSM8K, SQuAD, your current-events questions and
audio clips, split 60/20/20 per category. The test split is touched once, on Day 4."""

from __future__ import annotations

import json
import random
from pathlib import Path

DATA = Path("data")
QUERIES = DATA / "queries.jsonl"
PASSAGES = DATA / "passages.jsonl"
CURRENT = DATA / "current_events.jsonl"
AUDIO_MANIFEST = DATA / "audio" / "manifest.jsonl"

COUNTS = {"fact": 80, "math": 100, "doc": 100}
DISTRACTOR_PASSAGES = 400
SPLITS = (("train", 0.6), ("val", 0.2), ("test", 0.2))


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip() and not ln.lstrip().startswith("//")]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _split(items: list[dict], rng: random.Random) -> None:
    rng.shuffle(items)
    n = len(items)
    a, b = round(n * SPLITS[0][1]), round(n * (SPLITS[0][1] + SPLITS[1][1]))
    for i, it in enumerate(items):
        it["split"] = "train" if i < a else "val" if i < b else "test"


def build(seed: int = 42) -> dict[str, int]:
    from datasets import load_dataset

    rng = random.Random(seed)
    out: list[dict] = []

    tqa = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="validation")
    idx = rng.sample(range(len(tqa)), COUNTS["fact"])
    fact = [
        {
            "id": f"fact-{i:05d}",
            "category": "fact",
            "query": tqa[i]["question"],
            "gold": sorted(set(tqa[i]["answer"]["aliases"]) | {tqa[i]["answer"]["value"]}),
            "source": "TriviaQA rc.nocontext validation",
        }
        for i in idx
    ]

    gsm = load_dataset("openai/gsm8k", "main", split="test")
    idx = rng.sample(range(len(gsm)), COUNTS["math"])
    math = [
        {
            "id": f"math-{i:05d}",
            "category": "math",
            "query": gsm[i]["question"],
            "gold": gsm[i]["answer"].split("####")[-1].strip().replace(",", ""),
            "source": "GSM8K main test",
        }
        for i in idx
    ]

    squad = load_dataset("rajpurkar/squad", split="validation")
    by_ctx: dict[str, list[int]] = {}
    for i, c in enumerate(squad["context"]):
        by_ctx.setdefault(c, []).append(i)
    contexts = list(by_ctx)
    rng.shuffle(contexts)
    chosen, distract = contexts[: COUNTS["doc"]], contexts[COUNTS["doc"] :][:DISTRACTOR_PASSAGES]
    passages, doc = [], []
    for pid, ctx in enumerate(chosen + distract):
        row = squad[by_ctx[ctx][0]]
        passages.append({"id": pid, "title": row["title"].replace("_", " "), "text": ctx})
        if pid < len(chosen):
            q = squad[rng.choice(by_ctx[ctx])]
            doc.append(
                {
                    "id": f"doc-{q['id']}",
                    "category": "doc",
                    "query": q["question"],
                    "gold": sorted(set(q["answers"]["text"])),
                    "doc_id": pid,
                    "source": "SQuAD v1.1 validation",
                }
            )

    current = []
    for i, r in enumerate(read_jsonl(CURRENT)):
        current.append(
            {
                "id": f"current-{i:03d}",
                "category": "current",
                "query": r["query"],
                "gold": r["gold"] if isinstance(r["gold"], list) else [r["gold"]],
                "as_of": r.get("date"),
                "source": r.get("source", "hand-written"),
            }
        )

    for group in (fact, math, doc, current):
        _split(group, rng)
        out += group

    # Audio clips read an existing question aloud: same gold, same split (no leakage).
    by_id = {q["id"]: q for q in out}
    for i, a in enumerate(read_jsonl(AUDIO_MANIFEST)):
        orig = by_id.get(a["orig_id"])
        if orig is None:
            continue
        out.append(
            {
                **orig,
                "id": f"audio-{i:03d}",
                "category": orig["category"],
                "audio_path": a["path"],
                "orig_id": orig["id"],
                "input": "audio",
            }
        )

    write_jsonl(QUERIES, out)
    write_jsonl(PASSAGES, passages)
    counts: dict[str, int] = {}
    for q in out:
        k = f"{q.get('input', 'text')}:{q['category']}:{q['split']}"
        counts[k] = counts.get(k, 0) + 1
    return counts


# Development questions: the first build's three splits. Design choices (router kind, τ,
# calibration) are made on these by cross-validation; the "fresh" split is the final test.
DEV_SPLITS = ("train", "val", "test")
FRESH_COUNTS = {"fact": 40, "math": 50, "doc": 50}
CURRENT_FRESH = DATA / "current_events_fresh.jsonl"


def _sample_new(
    counts: dict[str, int], rng: random.Random, used: set[str], passages: list[dict]
) -> list[dict]:
    """New TriviaQA, GSM8K and SQuAD items that no earlier build used. Each SQuAD question's
    passage is appended to `passages` (re-run `index` afterwards). The order of random draws
    is fixed, so a seed always yields the same items."""
    from datasets import load_dataset

    tqa = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="validation")
    pool = [i for i in range(len(tqa)) if f"fact-{i:05d}" not in used]
    fact = [
        {
            "id": f"fact-{i:05d}",
            "category": "fact",
            "query": tqa[i]["question"],
            "gold": sorted(set(tqa[i]["answer"]["aliases"]) | {tqa[i]["answer"]["value"]}),
            "source": "TriviaQA rc.nocontext validation",
        }
        for i in rng.sample(pool, counts.get("fact", 0))
    ]

    gsm = load_dataset("openai/gsm8k", "main", split="test")
    pool = [i for i in range(len(gsm)) if f"math-{i:05d}" not in used]
    math = [
        {
            "id": f"math-{i:05d}",
            "category": "math",
            "query": gsm[i]["question"],
            "gold": gsm[i]["answer"].split("####")[-1].strip().replace(",", ""),
            "source": "GSM8K main test",
        }
        for i in rng.sample(pool, counts.get("math", 0))
    ]

    squad = load_dataset("rajpurkar/squad", split="validation")
    indexed = {p["text"] for p in passages}
    by_ctx: dict[str, list[int]] = {}
    for i, c in enumerate(squad["context"]):
        if c not in indexed:
            by_ctx.setdefault(c, []).append(i)
    contexts = sorted(by_ctx)
    rng.shuffle(contexts)
    next_id = max((p["id"] for p in passages), default=-1) + 1
    doc = []
    for k, ctx in enumerate(contexts[: counts.get("doc", 0)]):
        pid = next_id + k
        row = squad[by_ctx[ctx][0]]
        passages.append({"id": pid, "title": row["title"].replace("_", " "), "text": ctx})
        q = squad[rng.choice(by_ctx[ctx])]
        doc.append(
            {
                "id": f"doc-{q['id']}",
                "category": "doc",
                "query": q["question"],
                "gold": sorted(set(q["answers"]["text"])),
                "doc_id": pid,
                "source": "SQuAD v1.1 validation",
            }
        )
    return fact + math + doc


def _append_split(new: list[dict], split: str, existing: list[dict], passages: list[dict]):
    used = {q["id"] for q in existing}
    for q in new:
        if q["id"] in used:  # not assert: python -O would drop the check
            raise SystemExit(f"item {q['id']} is already in an earlier split")
        q["split"] = split
    write_jsonl(QUERIES, existing + new)
    write_jsonl(PASSAGES, passages)
    counts: dict[str, int] = {}
    for q in new:
        counts[f"{split}:{q['category']}"] = counts.get(f"{split}:{q['category']}", 0) + 1
    return counts


def build_fresh(seed: int = 2026) -> dict[str, int]:
    """A second, untouched test set ("fresh" split) from items the first build did not use.
    The first test split was seen while improving the design, so the final numbers come
    from these questions. New SQuAD passages are appended to passages.jsonl (re-run index)."""
    rng = random.Random(seed)
    existing = read_jsonl(QUERIES)
    if not existing:
        raise SystemExit("run build-dataset first")
    if any(q["split"] == "fresh" for q in existing):
        raise SystemExit("the fresh split already exists in data/queries.jsonl")
    passages = read_jsonl(PASSAGES)
    new = _sample_new(FRESH_COUNTS, rng, {q["id"] for q in existing}, passages)
    new += [
        {
            "id": f"current-f{i:03d}",
            "category": "current",
            "query": r["query"],
            "gold": r["gold"] if isinstance(r["gold"], list) else [r["gold"]],
            "as_of": r.get("date"),
            "source": r.get("source", "hand-written"),
        }
        for i, r in enumerate(read_jsonl(CURRENT_FRESH))
    ]
    return _append_split(new, "fresh", existing, passages)


# Splits added after the fresh test: "dev2" grows the practice set the router learns from, and
# "test2" is a held-out set that neither the frozen router nor a retrained one has seen.
EXTRA_SPLITS = ("dev2", "test2")
RESERVED_SPLITS = (*DEV_SPLITS, "fresh")


def build_more(split: str, counts: dict[str, int], seed: int) -> dict[str, int]:
    """Append a new split of TriviaQA, GSM8K and SQuAD items that no earlier split used."""
    if split in RESERVED_SPLITS or split not in EXTRA_SPLITS:
        raise SystemExit(f"split must be one of {EXTRA_SPLITS}")
    existing = read_jsonl(QUERIES)
    if not existing:
        raise SystemExit("run build-dataset first")
    if any(q["split"] == split for q in existing):
        raise SystemExit(f"the {split} split already exists in data/queries.jsonl")
    passages = read_jsonl(PASSAGES)
    new = _sample_new(counts, random.Random(seed), {q["id"] for q in existing}, passages)
    return _append_split(new, split, existing, passages)


def load_queries(split: str | None = None) -> list[dict]:
    """split: one split name, "dev" (train + val + test of the first build), "dev+" (dev plus
    the added practice split dev2), or None (all)."""
    qs = read_jsonl(QUERIES)
    if not qs:
        raise SystemExit("data/queries.jsonl is missing: run `neuroroute-eval build-dataset`")
    if split == "dev":
        return [q for q in qs if q["split"] in DEV_SPLITS]
    if split == "dev+":
        return [q for q in qs if q["split"] in (*DEV_SPLITS, "dev2")]
    return [q for q in qs if split is None or q["split"] == split]
