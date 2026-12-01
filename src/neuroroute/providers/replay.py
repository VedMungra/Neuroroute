"""Record-and-replay cache on disk. Every LLM response is saved once, so eval reruns are
free and repeatable. Keyed on the exact request (model, system, messages, temperature,
sample index)."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from dataclasses import asdict
from pathlib import Path

from neuroroute.providers.base import Completion


def request_key(
    model_id: str,
    system: str | None,
    messages: list[dict],
    temperature: float | None,
    sample_idx: int,
) -> str:
    blob = json.dumps(
        [model_id, system, messages, temperature, sample_idx], sort_keys=True, ensure_ascii=False
    )
    return hashlib.sha256(blob.encode()).hexdigest()


class ReplayCache:
    def __init__(self, path: Path | str = "data/replay.sqlite"):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("CREATE TABLE IF NOT EXISTS replay (k TEXT PRIMARY KEY, v TEXT NOT NULL)")
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    def get(self, key: str) -> Completion | None:
        with self._lock:
            row = self._db.execute("SELECT v FROM replay WHERE k = ?", (key,)).fetchone()
        if row is None:
            self.misses += 1
            return None
        self.hits += 1
        c = Completion(**json.loads(row[0]))
        c.replayed = True
        return c

    def get_json(self, key: str):
        """Generic namespaced entries (e.g. web search results) in the same file."""
        with self._lock:
            row = self._db.execute("SELECT v FROM replay WHERE k = ?", (key,)).fetchone()
        return None if row is None else json.loads(row[0])

    def put_json(self, key: str, value) -> None:
        with self._lock:
            self._db.execute(
                "INSERT OR REPLACE INTO replay (k, v) VALUES (?, ?)", (key, json.dumps(value))
            )
            self._db.commit()

    def put(self, key: str, c: Completion) -> None:
        with self._lock:
            self._db.execute(
                "INSERT OR REPLACE INTO replay (k, v) VALUES (?, ?)", (key, json.dumps(asdict(c)))
            )
            self._db.commit()
