"""Load the SQuAD passages into Qdrant with only the API's own dependencies, so a server
can build its index from the API image:

    docker compose run --rm -v ./data:/app/data:ro api \
        uv run --no-sync python -m neuroroute.tools.load_index

`neuroroute-eval index` does the same through this function.
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

from neuroroute.config import load_config
from neuroroute.settings import get_settings
from neuroroute.tools.retrieval import Embedder, Retriever

PASSAGES = Path("data/passages.jsonl")


async def load_index(
    path: Path = PASSAGES,
    recreate: bool = True,
    qdrant_url: str | None = None,
    collection: str | None = None,
) -> int:
    s = get_settings()
    cfg = load_config(s.config_dir)
    with path.open(encoding="utf-8") as f:
        passages = [json.loads(ln) for ln in f if ln.strip()]
    r = Retriever(
        qdrant_url or s.qdrant_url,
        collection or cfg.routing.retrieval.collection,
        Embedder(cfg.routing.retrieval.embed_model),
    )
    await r.ensure_collection(recreate=recreate)
    return await r.upsert(passages)


def main() -> None:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else PASSAGES
    n = asyncio.run(load_index(path))
    print(f"indexed {n} passages from {path}")


if __name__ == "__main__":
    main()
