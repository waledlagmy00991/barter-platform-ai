"""Adapter between their listing API and the AI service's /ai/search.

Their GET /api/listings returns serialized listings (id, title, price, availableQuantity,
minimumOrderQuantity, unit, condition, governorate, city, category{name}, company{...},
status, publishedAt). The AI service parses the buyer's Arabic query itself and answers
with exact and alternative listing ids. This module maps one into the other, keeps only
PUBLISHED rows, and puts the service's ids back onto the rows the bot already knows.

The API key is never stored here: the caller passes it at call time.
"""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any, Callable, Iterable, Mapping, Sequence

SEARCH_PATH = "/ai/search"
PUBLISHED = "PUBLISHED"
USER_AGENT = "barter-bot/1.0"
MAX_LISTINGS = 500          # their route has no pagination, so the adapter bounds the payload
TOP_K_MAX = 100             # the service rejects anything above this


def _num(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _text(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def map_listing(row: Mapping[str, Any]) -> dict | None:
    """One serialized listing -> the service's Listing shape."""
    listing_id = _text(row.get("id"))
    if not listing_id:
        return None
    category = row.get("category")
    category_name = category.get("name") if isinstance(category, Mapping) else category
    specifications = row.get("specification") or row.get("specifications")
    if isinstance(specifications, (Mapping, list)):
        specifications = json.dumps(specifications, ensure_ascii=False)
    return {
        "id": listing_id,
        "title": _text(row.get("title")) or "",
        "description": _text(row.get("description")) or "",
        "category": _text(category_name),
        "condition": (_text(row.get("condition")) or "").lower() or None,
        "city": _text(row.get("city")),
        "governorate": _text(row.get("governorate")),
        "specifications": _text(specifications),
        "price": _num(row.get("price")),
        "availableQuantity": _num(row.get("availableQuantity")),
        "unit": _text(row.get("unit")),
        "status": _text(row.get("status")),
    }


def published_only(rows: Iterable[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    """Only what a buyer may be shown. A row with no status at all is kept, since their
    public route already filters to PUBLISHED and a missing field is not a rejection."""
    out = []
    for row in rows:
        status = _text(row.get("status"))
        if status and status.upper() != PUBLISHED:
            continue
        out.append(row)
    return out


def ordered_rows(response: Mapping[str, Any], rows: Sequence[Mapping[str, Any]]) -> list[dict]:
    """Exact matches first, then alternatives, in the service's order, without duplicates."""
    by_id: dict[str, Mapping[str, Any]] = {}
    for row in rows:
        listing_id = _text(row.get("id"))
        if listing_id and listing_id not in by_id:
            by_id[listing_id] = row
    out: list[dict] = []
    seen: set[str] = set()
    for key in ("exact_listing_ids", "alternative_listing_ids"):
        for listing_id in response.get(key) or []:
            listing_id = str(listing_id)
            if listing_id in seen or listing_id not in by_id:
                continue
            seen.add(listing_id)
            out.append(dict(by_id[listing_id]))
    return out


class AiSearchClient:
    """Calls the AI service. No key is held on the instance; pass it per call."""

    def __init__(self, base_url: str, timeout: float = 8.0, top_k: int = 20,
                 max_listings: int = MAX_LISTINGS,
                 post: Callable[[str, dict, dict, float], tuple[int, bytes]] | None = None):
        self.base_url = (base_url or "").rstrip("/")
        self.timeout = timeout
        self.top_k = min(int(top_k), TOP_K_MAX)
        self.max_listings = max(1, int(max_listings))
        self._post = post or self._http_post

    @staticmethod
    def _http_post(url: str, payload: dict, headers: dict, timeout: float) -> tuple[int, bytes]:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(url, data=body, method="POST", headers={
            "Content-Type": "application/json", "User-Agent": USER_AGENT, **headers})
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.status, response.read()
        except urllib.error.HTTPError as err:
            return err.code, err.read() or b""

    def payload(self, query: str, rows: Iterable[Mapping[str, Any]],
                top_k: int | None = None) -> dict:
        listings = [mapped for mapped in (map_listing(row) for row in published_only(rows))
                    if mapped][: self.max_listings]
        return {"query": query, "top_k": min(int(top_k or self.top_k), TOP_K_MAX),
                "listings": listings}

    def search(self, query: str, rows: Iterable[Mapping[str, Any]],
               api_key: str | None = None, top_k: int | None = None) -> dict | None:
        """The service's answer, or None when it did not answer."""
        body = self.payload(query, rows, top_k)
        if not body["listings"]:
            return None
        headers = {"Accept": "application/json"}
        if api_key:
            headers["Authorization"] = "Bearer " + api_key
        try:
            status, raw = self._post(self.base_url + SEARCH_PATH, body, headers, self.timeout)
        except Exception:                                  # refused, DNS, timeout
            return None
        if status != 200:
            return None
        try:
            answer = json.loads(raw.decode("utf-8") or "null")
        except (UnicodeDecodeError, json.JSONDecodeError):
            return None
        return answer if isinstance(answer, Mapping) else None
