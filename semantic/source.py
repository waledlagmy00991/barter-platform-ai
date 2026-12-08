"""Their public listing endpoint, read only. No writes, no schema assumptions beyond the API."""
from __future__ import annotations

import json
import urllib.parse
import urllib.request
from typing import Any, Callable, Mapping

CONDITION_AR = {"scrap": "خردة", "new": "جديد", "used": "مستعمل", "refurbished": "مُجدّد"}
USER_AGENT = "barter-ai/1.0"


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


def normalize(row: Mapping[str, Any]) -> dict | None:
    """Their serializer row -> the flat shape the index stores."""
    listing_id = _text(row.get("id"))
    if not listing_id:
        return None
    category = row.get("category")
    company = row.get("company")
    images = row.get("images") or []
    condition = _text(row.get("condition"))
    return {
        "id": listing_id,
        "title": _text(row.get("title")) or "",
        "description": _text(row.get("description")) or "",
        "category": _text(category.get("name") if isinstance(category, Mapping) else category),
        "condition": condition,
        "condition_label": CONDITION_AR.get((condition or "").lower(), condition),
        "city": _text(row.get("city")),
        "governorate": _text(row.get("governorate")),
        "price": _num(row.get("price")),
        "unit": _text(row.get("unit")),
        "available_quantity": _num(row.get("availableQuantity")),
        "min_order": _num(row.get("minimumOrderQuantity")),
        "company": _text(company.get("name") if isinstance(company, Mapping) else company),
        "company_verified": (isinstance(company, Mapping)
                             and str(company.get("verificationStatus") or "").upper() == "VERIFIED"),
        "published_at": _text(row.get("publishedAt")),
        "image_url": _text(images[0]) if images else None,
    }


class ListingSource:
    def __init__(self, base_url: str, token: str | None = None, timeout: float = 6.0,
                 max_rows: int = 5000,
                 get: Callable[[str, dict, float], tuple[int, bytes]] | None = None):
        self.base_url = (base_url or "").rstrip("/")
        self.token = token
        self.timeout = timeout
        self.max_rows = max_rows
        self._get = get or self._http_get

    @staticmethod
    def _http_get(url: str, headers: dict, timeout: float) -> tuple[int, bytes]:
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, **headers})
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, response.read()

    def _fetch(self, path: str, params: dict | None = None) -> Any:
        url = f"{self.base_url}{path}"
        if params:
            url = f"{url}?{urllib.parse.urlencode(params)}"
        headers = {"Accept": "application/json"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        status, body = self._get(url, headers, self.timeout)
        if status != 200:
            raise RuntimeError(f"listing source returned {status}")
        return json.loads(body.decode("utf-8") or "null")

    def fetch_all(self) -> list[dict]:
        """Every published fixed-price listing. Their route has no pagination."""
        payload = self._fetch("/api/listings", {"sort": "newest"})
        rows = payload.get("data") if isinstance(payload, Mapping) else None
        if not isinstance(rows, list):
            raise RuntimeError("listing source returned no listing array")
        out = [normalize(row) for row in rows[: self.max_rows]]
        return [row for row in out if row]

    def fetch_one(self, listing_id: str) -> dict | None:
        """One listing, fresh. None when it is gone (sold, paused, removed)."""
        try:
            payload = self._fetch(f"/api/listings/{urllib.parse.quote(str(listing_id))}")
        except RuntimeError:
            return None
        row = payload.get("data") if isinstance(payload, Mapping) else None
        return normalize(row) if isinstance(row, Mapping) else None
