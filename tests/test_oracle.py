"""Oracle labels must come from each route's own model, and failed cells must be retried."""

from types import SimpleNamespace

from neuroroute.eval import harness
from neuroroute.eval.data import read_jsonl
from neuroroute.providers.base import ProviderError
from neuroroute.providers.gateway import Gateway

from .conftest import FakeProvider, make_engine

ITEMS = [
    {"id": "fact-000", "category": "fact", "split": "train", "query": "q one?", "gold": ["42"]},
    {"id": "fact-001", "category": "fact", "split": "val", "query": "q two?", "gold": ["7"]},
]


def _comp(cfg, providers):
    gw = Gateway(cfg, providers, attempts=1, backoff_initial=0.0, allow_fallback=False)
    return SimpleNamespace(cfg=cfg, engine=make_engine(cfg, gw))


def _providers(groq_down: bool):
    p = {n: FakeProvider(n) for n in ("groq", "openrouter", "anthropic")}
    if groq_down:
        p["groq"].fail_with = ProviderError("429 rate limit", provider="groq", retryable=True)
        p["groq"].fail_times = -1
    return p


async def test_oracle_never_falls_back_and_retries_failed_cells(cfg, tmp_path, monkeypatch):
    monkeypatch.setattr(harness, "ORACLE", tmp_path / "oracle.jsonl")
    n_cells = len(ITEMS) * len(cfg.route_names)

    # Groq is rate limited: every cell fails, and no other model answers in its place.
    down = _providers(groq_down=True)
    rows = await harness.run_oracle(_comp(cfg, down), ITEMS, concurrency=2)
    assert len(rows) == n_cells and all(r["error"] for r in rows)
    assert down["openrouter"].calls == [] and down["anthropic"].calls == []

    # Next run (Groq back): the failed cells run again and replace their error rows.
    up = _providers(groq_down=False)
    rows = await harness.run_oracle(_comp(cfg, up), ITEMS, concurrency=2)
    assert len(rows) == n_cells
    assert not any(r.get("error") for r in rows)
    assert {(r["id"], r["route"]) for r in rows} == {
        (i["id"], r) for i in ITEMS for r in cfg.route_names
    }
    assert [r["correct"] for r in rows if r["id"] == "fact-000"] == [True] * len(cfg.route_names)

    # A third run has nothing left to do.
    again = _providers(groq_down=False)
    await harness.run_oracle(_comp(cfg, again), ITEMS, concurrency=2)
    assert again["groq"].calls == []
    assert len(read_jsonl(harness.ORACLE)) == n_cells


async def test_gateway_without_fallback_raises(cfg):
    p = _providers(groq_down=True)
    gw = Gateway(cfg, p, attempts=1, backoff_initial=0.0, allow_fallback=False)
    try:
        await gw.complete("small", [{"role": "user", "content": "hi"}])
    except Exception as e:
        assert "groq" in str(e) or "429" in str(e)
    else:
        raise AssertionError("expected the call to fail without fallback")
    assert p["openrouter"].calls == []


def test_rescore_updates_labels_from_saved_answers(tmp_path, monkeypatch):
    from neuroroute.eval.data import write_jsonl

    monkeypatch.setattr(harness, "ORACLE", tmp_path / "oracle.jsonl")
    monkeypatch.setattr(harness, "QUERIES", tmp_path / "queries.jsonl")
    write_jsonl(
        harness.QUERIES,
        [{"id": "doc-000", "category": "doc", "split": "train", "query": "q", "gold": ["reneged"]}],
    )
    row = {"id": "doc-000", "route": "small_rag", "category": "doc", "split": "train"}
    write_jsonl(
        harness.ORACLE,
        [
            # Scored wrong under the old F1-only rule; right under the current scorer.
            {
                **row,
                "answer": "He reneged on them.",
                "majority": "He reneged on them.",
                "correct": False,
                "correct_majority": False,
            },
            {
                **row,
                "route": "large",
                "answer": "He spared the city.",
                "majority": "x",
                "correct": False,
                "correct_majority": False,
            },
            {**row, "route": "small", "error": "429", "correct": False, "correct_majority": False},
        ],
    )
    changed, total = harness.rescore_oracle()
    rows = {r["route"]: r for r in read_jsonl(harness.ORACLE)}
    assert (changed, total) == (1, 3)
    assert rows["small_rag"]["correct"] and rows["small_rag"]["correct_majority"]
    assert not rows["large"]["correct"] and not rows["small"]["correct"]
