"""The index file: build, change, drop, and survive a restart."""
import numpy as np

from semantic.index import ListingIndex
from tests.fake_semantic import FakeEmbedder, row


def _index(rows):
    embedder = FakeEmbedder()
    vectors = embedder.embed_passages([r["title"] for r in rows])
    return ListingIndex.build(rows, vectors, {"count": len(rows), "built_at_ts": 0.0})


def test_roundtrip_keeps_ids_rows_and_vectors(tmp_path):
    index = _index([row("a1", "خردة حديد", 18500.0), row("a2", "حديد جديد", 39500.0)])
    index.save(tmp_path)
    loaded = ListingIndex.load(tmp_path)
    assert loaded.ids == ["a1", "a2"]
    assert loaded.rows[0]["price"] == 18500.0
    assert np.allclose(loaded.vectors, index.vectors)
    assert loaded.meta["count"] == 2


def test_missing_directory_loads_as_none(tmp_path):
    assert ListingIndex.load(tmp_path / "nothing") is None


def test_upsert_replaces_in_place_and_appends_new(tmp_path):
    index = _index([row("a1", "خردة حديد", 18500.0)])
    embedder = FakeEmbedder()
    changed = [row("a1", "خردة حديد", 19900.0), row("a9", "نحاس أحمر", 90000.0)]
    added = index.upsert(changed, embedder.embed_passages([r["title"] for r in changed]))
    assert added == 1
    assert index.ids == ["a1", "a9"]
    assert index.rows[0]["price"] == 19900.0
    assert index.vectors.shape == (2, 32)


def test_drop_removes_rows_and_vectors(tmp_path):
    index = _index([row("a1", "خردة حديد", 18500.0), row("a2", "حديد جديد", 39500.0)])
    assert index.drop(["a1"]) == 1
    assert index.ids == ["a2"]
    assert index.vectors.shape == (1, 32)
    assert index.drop(["nothing"]) == 0
