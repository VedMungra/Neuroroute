"""Qdrant retrieval with fastembed (BAAI/bge-small-en-v1.5) embeddings on CPU. The same
embedder supplies the router's query features."""

from __future__ import annotations

import asyncio
from collections import OrderedDict
from dataclasses import dataclass
from functools import cached_property

import numpy as np


@dataclass
class Passage:
    id: int
    text: str
    title: str
    score: float


class Embedder:
    dim = 384
    # Texts per ONNX run. fastembed's default (256) runs a whole upsert chunk at once, and
    # 128 long passages peak at about 4.4 GB: more than the API's 1.5 GB limit on a server.
    # At 16 the full passage load peaks at about 0.9 GB, runs faster, and the vectors are
    # identical (measured on the API image, 2 CPUs).
    batch_size = 16

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5"):
        self.model_name = model_name
        self._recent: OrderedDict[str, np.ndarray] = OrderedDict()

    @cached_property
    def _model(self):
        from fastembed import TextEmbedding  # heavy import, loaded on first use

        return TextEmbedding(self.model_name)

    def embed(self, texts: list[str]) -> np.ndarray:
        # One question is embedded by the semantic cache, then by the router: the second
        # call reuses the first.
        if len(texts) == 1 and texts[0] in self._recent:
            self._recent.move_to_end(texts[0])
            return self._recent[texts[0]][None, :]
        vecs = np.asarray(
            list(self._model.embed(texts, batch_size=self.batch_size)), dtype=np.float32
        )
        if len(texts) == 1:
            self._recent[texts[0]] = vecs[0]
            while len(self._recent) > 256:
                self._recent.popitem(last=False)
        return vecs

    async def aembed(self, texts: list[str]) -> np.ndarray:
        return await asyncio.to_thread(self.embed, texts)


class Retriever:
    def __init__(self, url: str, collection: str, embedder: Embedder):
        from qdrant_client import AsyncQdrantClient

        self.client = AsyncQdrantClient(url=url)
        self.collection = collection
        self.embedder = embedder

    async def ensure_collection(self, recreate: bool = False) -> None:
        from qdrant_client.models import Distance, VectorParams

        exists = await self.client.collection_exists(self.collection)
        if exists and recreate:
            await self.client.delete_collection(self.collection)
            exists = False
        if not exists:
            await self.client.create_collection(
                self.collection,
                vectors_config=VectorParams(size=self.embedder.dim, distance=Distance.COSINE),
            )

    async def upsert(self, passages: list[dict], batch: int = 128) -> int:
        """passages: [{"id": int, "text": str, "title": str}]"""
        from qdrant_client.models import PointStruct

        n = 0
        for i in range(0, len(passages), batch):
            chunk = passages[i : i + batch]
            vecs = await self.embedder.aembed([p["text"] for p in chunk])
            await self.client.upsert(
                self.collection,
                points=[
                    PointStruct(
                        id=p["id"],
                        vector=v.tolist(),
                        payload={"text": p["text"], "title": p.get("title", "")},
                    )
                    for p, v in zip(chunk, vecs, strict=True)
                ],
            )
            n += len(chunk)
        return n

    async def search(self, query: str, k: int = 4) -> list[Passage]:
        vec = (await self.embedder.aembed([query]))[0]
        res = await self.client.query_points(self.collection, query=vec.tolist(), limit=k)
        return [
            Passage(
                id=int(p.id),
                text=p.payload.get("text", ""),
                title=p.payload.get("title", ""),
                score=float(p.score),
            )
            for p in res.points
        ]

    async def healthy(self) -> bool:
        try:
            await self.client.get_collections()
            return True
        except Exception:
            return False
