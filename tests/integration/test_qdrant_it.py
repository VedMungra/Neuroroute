"""Real Qdrant with the real embedding model: retrieval finds the right passage, and the
index loader the server uses works end to end."""

import json

import pytest

from neuroroute.tools.load_index import load_index
from neuroroute.tools.retrieval import Embedder, Retriever

PASSAGES = [
    {
        "id": 0,
        "title": "Normans",
        "text": "The Normans were a people who gave their name to "
        "Normandy, a region in France, in the 10th and 11th centuries.",
    },
    {
        "id": 1,
        "title": "Photosynthesis",
        "text": "Photosynthesis is the process plants use to "
        "turn light, water and carbon dioxide into glucose and oxygen.",
    },
    {
        "id": 2,
        "title": "Mount Everest",
        "text": "Mount Everest, at 8,849 metres, is Earth's "
        "highest mountain above sea level, on the border of Nepal and China.",
    },
    {
        "id": 3,
        "title": "Python",
        "text": "Python is a programming language created by Guido "
        "van Rossum and first released in 1991.",
    },
]


@pytest.fixture(scope="module")
def embedder():
    return Embedder("BAAI/bge-small-en-v1.5")


async def test_search_returns_the_matching_passage_first(qdrant_url, collection, embedder):
    r = Retriever(qdrant_url, collection, embedder)
    assert await r.healthy()
    await r.ensure_collection(recreate=True)
    assert await r.upsert(PASSAGES) == len(PASSAGES)
    for query, title in [
        ("Which region of France is named after the Normans?", "Normans"),
        ("What do plants make from sunlight?", "Photosynthesis"),
        ("How tall is the highest mountain?", "Mount Everest"),
        ("Who created the Python language?", "Python"),
    ]:
        hits = await r.search(query, k=2)
        assert hits[0].title == title, (query, [h.title for h in hits])


async def test_reindexing_replaces_instead_of_duplicating(qdrant_url, collection, embedder):
    r = Retriever(qdrant_url, collection, embedder)
    await r.ensure_collection(recreate=True)
    await r.upsert(PASSAGES)
    await r.upsert(PASSAGES)  # same ids: an update, not new points
    hits = await r.search("Normandy", k=4)
    assert len({h.text for h in hits}) == len(hits)


async def test_load_index_from_a_passages_file(qdrant_url, collection, tmp_path):
    path = tmp_path / "passages.jsonl"
    path.write_text("\n".join(json.dumps(p) for p in PASSAGES), encoding="utf-8")
    n = await load_index(path, qdrant_url=qdrant_url, collection=collection)
    assert n == len(PASSAGES)


async def test_unreachable_qdrant_reports_unhealthy(embedder):
    assert not await Retriever("http://localhost:1", "none", embedder).healthy()
