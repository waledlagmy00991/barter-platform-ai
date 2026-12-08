"""Deterministic stand-ins: no model download, no network, same interfaces."""
from __future__ import annotations

import hashlib

import numpy as np

DIM = 32


def _bucket(token: str) -> int:
    return int(hashlib.sha256(token.encode("utf-8")).hexdigest()[:8], 16) % DIM


class FakeEmbedder:
    """Bag of words hashed into a fixed vector: crude, but it ranks shared words together."""

    name = "fake-embedder"

    def __init__(self):
        self.passages: list[str] = []

    def _one(self, text: str) -> np.ndarray:
        vector = np.zeros(DIM, dtype=np.float32)
        for token in (text or "").replace("|", " ").split():
            vector[_bucket(token)] += 1.0
        norm = np.linalg.norm(vector)
        return vector / norm if norm else vector

    def embed(self, texts, prefix=""):
        return np.vstack([self._one(t) for t in texts]) if texts else np.zeros((0, DIM), np.float32)

    def embed_passages(self, texts):
        self.passages.extend(texts)
        return self.embed(texts)

    def embed_queries(self, texts):
        return self.embed(texts)


class FakeSource:
    """Stands in for their public listing API, including the by-id read."""

    def __init__(self, rows, base_url="http://source.test"):
        self.rows = {row["id"]: dict(row) for row in rows}
        self.base_url = base_url
        self.fetched_one: list[str] = []

    def fetch_all(self):
        return [dict(row) for row in self.rows.values()]

    def fetch_one(self, listing_id):
        self.fetched_one.append(listing_id)
        row = self.rows.get(listing_id)
        return dict(row) if row else None


def row(listing_id, title, price, unit="طن", available=40.0, minimum=5.0,
        city="العاشر من رمضان", condition="scrap", company="النور للمعادن"):
    return {"id": listing_id, "title": title, "description": "", "category": "حديد تسليح",
            "condition": condition, "condition_label": "خردة", "city": city,
            "governorate": "الشرقية", "price": price, "unit": unit,
            "available_quantity": available, "min_order": minimum, "company": company,
            "company_verified": True, "published_at": "2026-12-01T09:30:00.000Z",
            "image_url": None}
