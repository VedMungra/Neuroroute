import numpy as np

from neuroroute.tools.retrieval import Embedder


class _FakeModel:
    def __init__(self):
        self.calls = []

    def embed(self, texts, batch_size=256):
        self.calls.append((len(texts), batch_size))
        return (np.full(Embedder.dim, i, dtype=np.float32) for i, _ in enumerate(texts))


def test_embedder_runs_small_batches_so_the_index_load_fits_the_api_memory_limit():
    # fastembed's default batch (256) put a whole 128-passage upsert chunk through ONNX at
    # once and peaked near 4.4 GB, which the server's 1.5 GB API limit killed.
    e = Embedder()
    fake = _FakeModel()
    e.__dict__["_model"] = fake  # skip loading the real model
    vecs = e.embed([f"passage {i}" for i in range(128)])
    assert fake.calls == [(128, 16)]
    assert vecs.shape == (128, Embedder.dim)
    assert vecs.dtype == np.float32
    assert Embedder.batch_size <= 32
