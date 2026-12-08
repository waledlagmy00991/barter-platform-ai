"""Index the listings, rank them semantically, keep quoted prices current."""
from __future__ import annotations

import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from .embedder import DEFAULT_MODEL_DIR, E5Embedder, document_text
from .index import ListingIndex
from .source import ListingSource

MASS_GRAMS = {"جرام": 1.0, "جم": 1.0, "كجم": 1000.0, "كيلو": 1000.0, "كيلوجرام": 1000.0,
              "طن": 1_000_000.0}


def comparable(value: float, unit: str | None, row_unit: str | None) -> float | None:
    """Convert within mass units only. Different units are never compared."""
    if not unit or not row_unit:
        return None
    if unit == row_unit:
        return value
    left, right = MASS_GRAMS.get(unit), MASS_GRAMS.get(row_unit)
    if left and right:
        return value * left / right
    return None


def _passes(row: Mapping[str, Any], filters: Mapping[str, Any]) -> bool:
    if not filters:
        return True
    city = filters.get("city")
    if city and city not in (row.get("city") or ""):
        return False
    governorate = filters.get("governorate")
    if governorate and governorate not in (row.get("governorate") or ""):
        return False
    condition = filters.get("condition")
    if condition and (row.get("condition") or "").lower() != str(condition).lower():
        return False
    max_price = filters.get("max_price")
    if max_price is not None:
        price = row.get("price")
        if price is None or price > float(max_price):
            return False
    min_quantity = filters.get("min_quantity")
    if min_quantity is not None:
        wanted = comparable(float(min_quantity), filters.get("unit"), row.get("unit"))
        if wanted is not None:
            available = row.get("available_quantity")
            minimum = row.get("min_order")
            if available is not None and available < wanted:
                return False
            if minimum is not None and minimum > wanted:
                return False
    return True


def _public(row: Mapping[str, Any], score: float | None = None) -> dict:
    """The shape the bot consumes: their serializer's field names, plus a score."""
    out = {
        "id": row.get("id"),
        "title": row.get("title"),
        "description": row.get("description"),
        "category": row.get("category"),
        "condition": row.get("condition"),
        "city": row.get("city"),
        "governorate": row.get("governorate"),
        "price": row.get("price"),
        "unit": row.get("unit"),
        "availableQuantity": row.get("available_quantity"),
        "minimumOrderQuantity": row.get("min_order"),
        "company": row.get("company"),
        "companyVerified": bool(row.get("company_verified")),
        "imageUrl": row.get("image_url"),
    }
    if score is not None:
        out["score"] = round(float(score), 4)
    return out


class ListingSearchService:
    def __init__(self, source: ListingSource, embedder: Any, index_dir: str | Path,
                 delta_minutes: int = 10, lazy_minutes: int = 15, refresh_top: int = 5,
                 top_k: int = 20, clock=time.time):
        self.source = source
        self.embedder = embedder
        self.index_dir = Path(index_dir)
        self.delta_minutes = delta_minutes
        self.lazy_minutes = lazy_minutes
        self.refresh_top = refresh_top
        self.top_k = top_k
        self.clock = clock
        self._index: ListingIndex | None = None
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ index
    @property
    def index(self) -> ListingIndex:
        if self._index is None:
            self._index = ListingIndex.load(self.index_dir) or ListingIndex()
        return self._index

    def age_minutes(self) -> float | None:
        built = self.index.meta.get("built_at_ts")
        return None if built is None else (self.clock() - float(built)) / 60.0

    def refresh(self, full: bool = False) -> dict:
        """Pull the source, embed what is new or changed, drop what is gone."""
        with self._lock:
            rows = self.source.fetch_all()
            index = self.index
            if full or not index.ids:
                vectors = self.embedder.embed_passages([document_text(r) for r in rows])
                index = ListingIndex.build(rows, vectors, {})
                added, removed = len(rows), 0
            else:
                known = {rid: i for i, rid in enumerate(index.ids)}
                changed = [r for r in rows if rid_key(r) not in known
                           or index.rows[known[rid_key(r)]] != r]
                added = len(changed)
                if changed:
                    index.upsert(changed, self.embedder.embed_passages(
                        [document_text(r) for r in changed]))
                present = {rid_key(r) for r in rows}
                removed = index.drop([rid for rid in index.ids if rid not in present])
            index.meta = {
                "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "built_at_ts": self.clock(),
                "count": len(index.ids),
                "model": getattr(self.embedder, "name", "unknown"),
                "dim": index.dim,
                "source": self.source.base_url,
            }
            index.save(self.index_dir)
            self._index = index
            return {"count": len(index.ids), "embedded": added, "dropped": removed,
                    "full": bool(full or added == len(rows))}

    def maybe_refresh(self) -> None:
        age = self.age_minutes()
        if age is None or age > self.lazy_minutes:
            self.refresh(full=self.index.meta.get("count", 0) == 0)

    # ----------------------------------------------------------------- search
    def search(self, query: str, filters: Mapping[str, Any] | None = None,
               top_k: int | None = None) -> dict:
        self.maybe_refresh()
        index = self.index
        limit = int(top_k or self.top_k)
        if not index.ids:
            return {"results": [], "count": 0, "indexed_at": index.meta.get("built_at"),
                    "refreshed": 0}
        scores = index.scores(self.embedder.embed_queries([query])[0])
        order = sorted(range(len(index.ids)), key=lambda i: -float(scores[i]))
        picked: list[tuple[dict, float]] = []
        for i in order:
            row = index.rows[i]
            if _passes(row, filters or {}):
                picked.append((row, float(scores[i])))
            if len(picked) >= limit:
                break

        refreshed = 0
        results: list[dict] = []
        for row, score in picked:
            fresh = None
            if refreshed < self.refresh_top:
                refreshed += 1
                fresh = self.source.fetch_one(row["id"])
                if fresh is None:                       # sold or paused since the index was built
                    index.drop([row["id"]])
                    continue
                if fresh != row:
                    index.replace_row(fresh)
                    row = fresh
            results.append(_public(row, score))
        if refreshed:
            index.save(self.index_dir)
        return {"results": results, "count": len(results),
                "indexed_at": index.meta.get("built_at"), "refreshed": refreshed}


def rid_key(row: Mapping[str, Any]) -> str:
    return str(row.get("id"))


def build_service() -> ListingSearchService | None:
    """From the environment, or None when the service is not configured."""
    base_url = (os.environ.get("BIKIA_API_URL") or "").strip()
    if not base_url:
        return None
    return ListingSearchService(
        source=ListingSource(base_url, token=(os.environ.get("BIKIA_API_TOKEN") or "").strip() or None),
        embedder=E5Embedder(os.environ.get("E5_MODEL_DIR", DEFAULT_MODEL_DIR)),
        index_dir=os.environ.get("SEMANTIC_INDEX_DIR", "/data/listing-index"),
        delta_minutes=int(os.environ.get("SEMANTIC_DELTA_MINUTES", "10")),
        lazy_minutes=int(os.environ.get("SEMANTIC_LAZY_MINUTES", "15")),
        refresh_top=int(os.environ.get("SEMANTIC_REFRESH_TOP", "5")),
    )
