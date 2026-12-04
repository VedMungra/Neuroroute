"""Growing the practice set and adding a new held-out split never reuses a question or a
passage. The Hugging Face datasets are replaced by small fakes, so this runs offline."""

import sys
import types

import pytest

from neuroroute.eval import data


class FakeDataset(list):
    def __getitem__(self, key):
        if isinstance(key, str):
            return [row[key] for row in self]
        return list.__getitem__(self, key)


def fake_datasets():
    tqa = FakeDataset(
        {"question": f"Trivia {i}?", "answer": {"aliases": [f"A{i}"], "value": f"A{i}"}}
        for i in range(40)
    )
    gsm = FakeDataset({"question": f"Sum {i}?", "answer": f"work #### {i}"} for i in range(40))
    squad = FakeDataset(
        {
            "id": f"sq{i}",
            "title": f"Topic_{i // 2}",
            "context": f"Passage number {i // 2}.",
            "question": f"Doc question {i}?",
            "answers": {"text": [f"ans{i}"]},
        }
        for i in range(80)
    )
    by_name = {"mandarjoshi/trivia_qa": tqa, "openai/gsm8k": gsm, "rajpurkar/squad": squad}
    mod = types.ModuleType("datasets")
    mod.load_dataset = lambda name, *a, **k: by_name[name]
    return mod


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "datasets", fake_datasets())
    monkeypatch.setattr(data, "QUERIES", tmp_path / "queries.jsonl")
    monkeypatch.setattr(data, "PASSAGES", tmp_path / "passages.jsonl")
    data.write_jsonl(
        data.QUERIES,
        [
            {"id": "fact-00001", "category": "fact", "query": "q", "gold": ["a"], "split": "train"},
            {"id": "math-00002", "category": "math", "query": "q", "gold": "2", "split": "test"},
        ],
    )
    data.write_jsonl(data.PASSAGES, [{"id": 0, "title": "Topic 0", "text": "Passage number 0."}])
    return tmp_path


def test_new_splits_never_reuse_questions_or_passages(workspace):
    counts = data.build_more("dev2", {"fact": 10, "math": 10, "doc": 8}, seed=1)
    assert counts == {"dev2:fact": 10, "dev2:math": 10, "dev2:doc": 8}
    data.build_more("test2", {"fact": 5, "math": 5, "doc": 5}, seed=2)

    qs = data.read_jsonl(data.QUERIES)
    ids = [q["id"] for q in qs]
    assert len(ids) == len(set(ids)) == 2 + 28 + 15  # no question used twice
    assert "fact-00001" not in [q["id"] for q in qs if q["split"] in ("dev2", "test2")]
    passages = data.read_jsonl(data.PASSAGES)
    texts = [p["text"] for p in passages]
    assert len(texts) == len(set(texts)) == 1 + 8 + 5  # each doc question brings a new passage
    assert sorted(p["id"] for p in passages) == list(range(14))
    by_id = {p["id"]: p for p in passages}
    for q in qs:
        if q["category"] == "doc" and q["split"] in ("dev2", "test2"):
            assert by_id[q["doc_id"]]["text"] != "Passage number 0."  # never the old passage


def test_dev_plus_pool_and_split_rules(workspace):
    data.build_more("dev2", {"fact": 3, "math": 3, "doc": 2}, seed=1)
    assert len(data.load_queries("dev")) == 2  # the frozen pool is unchanged
    assert len(data.load_queries("dev+")) == 2 + 8
    with pytest.raises(SystemExit, match="already exists"):
        data.build_more("dev2", {"fact": 1}, seed=3)
    with pytest.raises(SystemExit, match="split must be one of"):
        data.build_more("fresh", {"fact": 1}, seed=3)


def test_same_seed_same_items(workspace, tmp_path, monkeypatch):
    data.build_more("dev2", {"fact": 6, "math": 6, "doc": 4}, seed=7)
    first = [q["id"] for q in data.load_queries("dev2")]
    # rebuild from the same starting point in a second folder
    other = tmp_path / "again"
    other.mkdir()
    monkeypatch.setattr(data, "QUERIES", other / "queries.jsonl")
    monkeypatch.setattr(data, "PASSAGES", other / "passages.jsonl")
    data.write_jsonl(
        data.QUERIES,
        [
            {"id": "fact-00001", "category": "fact", "query": "q", "gold": ["a"], "split": "train"},
            {"id": "math-00002", "category": "math", "query": "q", "gold": "2", "split": "test"},
        ],
    )
    data.write_jsonl(data.PASSAGES, [{"id": 0, "title": "Topic 0", "text": "Passage number 0."}])
    data.build_more("dev2", {"fact": 6, "math": 6, "doc": 4}, seed=7)
    assert [q["id"] for q in data.load_queries("dev2")] == first
