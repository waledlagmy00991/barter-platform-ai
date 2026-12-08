"""Adapter: run the bot's ``search_listings`` action against the platform's marketplace API.

The endpoint already exists and is public (branch ``bikia-mern``)::

    GET /api/listings?q=&categoryId=&type=&minPrice=&maxPrice=&governorate=&city=&condition=&sort=
    -> 200 {"success": true, "message": "...", "data": [ ...serialized listings... ]}

It always filters ``status = PUBLISHED`` and ``salesMethod = FIXED_PRICE``. There is no
pagination and there are no quantity filters, so this client caps how many rows it reads
and does the quantity filtering locally: a listing that cannot cover the asked quantity,
or that demands a bigger minimum order, is not an answer.

Nothing in the platform's code is touched: this module only calls their public route.
Standard library only.
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping

DEFAULT_LIMIT = 5
DEFAULT_MAX_SCAN = 200        # hard cap on rows read and scored per turn

STATUS_OK = "ok"                                # at least one listing came back
STATUS_EMPTY = "empty"                          # the call worked, nothing matched
STATUS_UNKNOWN_MATERIAL = "unknown_material"    # abstained before calling
STATUS_UNAVAILABLE = "unavailable"              # network, timeout, 401/403/5xx
STATUS_BAD_RESPONSE = "bad_response"            # 200 with a body we cannot read

_ENVELOPE_KEYS = ("data", "listings", "items", "results")

# Mass units the corpus and the listings both use. A quantity in kilos can be compared
# with a listing priced per ton; anything else cannot be compared at all.
MASS_GRAMS = {"طن": 1_000_000, "كجم": 1_000, "كيلو": 1_000, "كيلوجرام": 1_000, "جرام": 1}


@dataclass
class Listing:
    """One listing, normalized. Money and quantities are floats or None."""

    id: str | None = None
    title: str = ""
    description: str = ""
    type: str | None = None
    sales_method: str | None = None
    price: float | None = None
    unit: str | None = None
    quantity_available: float | None = None
    min_order: float | None = None
    condition: str | None = None
    governorate: str | None = None
    city: str | None = None
    category: str | None = None
    company: str | None = None
    company_verified: bool = False
    image_url: str | None = None
    unit_mismatch: bool = False

    def to_dict(self) -> dict:
        return dict(self.__dict__)


@dataclass
class SearchResult:
    status: str
    listings: list[Listing] = field(default_factory=list)
    query: dict = field(default_factory=dict)
    detail: str | None = None
    filtered_out: int = 0

    @property
    def ok(self) -> bool:
        return self.status == STATUS_OK

    def to_dict(self) -> dict:
        return {
            "status": self.status,
            "listings": [l.to_dict() for l in self.listings],
            "query": dict(self.query),
            "detail": self.detail,
            "filtered_out": self.filtered_out,
        }


def _text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        value = value[0] if value else ""
    return str(value).strip()


def _num(value: Any) -> float | None:
    """Prisma serializes Decimal as a string; accept both."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    raw = str(value).strip().replace(",", "")
    if not raw:
        return None
    try:
        return float(raw)
    except ValueError:
        return None


def _pick(row: Mapping[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in row and row[key] is not None:
            return row[key]
    return None


def _named(value: Any) -> str | None:
    """``{"name": "..."}`` or a plain string."""
    if isinstance(value, Mapping):
        return _text(_pick(value, "name", "title", "label")) or None
    return _text(value) or None


def _rows(payload: Any) -> list[Mapping[str, Any]] | None:
    """Pull the listing rows out of a response body, or None if the shape is unknown."""
    if isinstance(payload, list):
        return [r for r in payload if isinstance(r, Mapping)]
    if not isinstance(payload, Mapping):
        return None
    for key in _ENVELOPE_KEYS:
        inner = payload.get(key)
        if isinstance(inner, list):
            return [r for r in inner if isinstance(r, Mapping)]
        if isinstance(inner, Mapping):
            for sub in _ENVELOPE_KEYS:
                if isinstance(inner.get(sub), list):
                    return [r for r in inner[sub] if isinstance(r, Mapping)]
    return None


def _first_image(row: Mapping[str, Any]) -> str | None:
    direct = _text(_pick(row, "imageUrl", "image"))
    if direct:
        return direct
    images = row.get("images")
    if isinstance(images, list):
        for item in images:
            if isinstance(item, str) and item.strip():
                return item.strip()
            if isinstance(item, Mapping):
                url = _text(item.get("url"))
                if url:
                    return url
    return None


def _comparable(value: float, wanted_unit: str | None, listing_unit: str | None) -> float | None:
    """The asked quantity in the listing's unit, or None when the two cannot be compared."""
    if not wanted_unit or not listing_unit or wanted_unit == listing_unit:
        return value
    if wanted_unit in MASS_GRAMS and listing_unit in MASS_GRAMS:
        return value * MASS_GRAMS[wanted_unit] / MASS_GRAMS[listing_unit]
    return None


def normalize_listing(row: Mapping[str, Any], wanted_unit: str | None = None) -> Listing:
    unit = _text(_pick(row, "unit", "unitName")) or None
    company = _pick(row, "company", "seller", "supplier")
    verification = ""
    if isinstance(company, Mapping):
        verification = _text(_pick(company, "verificationStatus", "status")).upper()
    return Listing(
        id=_text(_pick(row, "id", "_id", "listingId")) or None,
        title=_text(_pick(row, "title", "name")),
        description=_text(_pick(row, "description", "details")),
        type=(_text(_pick(row, "type")) or None),
        sales_method=_text(_pick(row, "salesMethod")) or None,
        price=_num(_pick(row, "price", "unitPrice", "amount")),
        unit=unit,
        quantity_available=_num(_pick(row, "availableQuantity", "available_quantity",
                                      "quantity", "totalQuantity")),
        min_order=_num(_pick(row, "minimumOrderQuantity", "minimumOrder", "minimum_order_quantity",
                             "minOrder", "min_order")),
        condition=(_text(_pick(row, "condition", "materialCondition")) or None),
        governorate=_text(_pick(row, "governorate", "state", "region")) or None,
        city=_text(_pick(row, "city", "town")) or None,
        category=_named(_pick(row, "category", "materialCategory")),
        company=_named(company),
        company_verified=verification == "VERIFIED",
        image_url=_first_image(row),
        unit_mismatch=bool(wanted_unit and unit and wanted_unit != unit),
    )


class ListingsClient:
    """Calls the platform's marketplace search with the bot's action dict.

    ``get`` is injectable for tests; by default it uses ``urllib``.
    """

    def __init__(
        self,
        base_url: str,
        token: str | None = None,
        timeout: float = 6.0,
        limit: int = DEFAULT_LIMIT,
        max_scan: int = DEFAULT_MAX_SCAN,
        get: Callable[[str, dict, float], tuple[int, bytes]] | None = None,
        semantic_url: str | None = None,
        post: Callable[[str, dict, dict, float], tuple[int, bytes]] | None = None,
        ai_search_url: str | None = None,
        ai_key_provider: Callable[[], str | None] | None = None,
        ai_timeout: float = 8.0,
    ):
        self.base_url = (base_url or "").rstrip("/")
        # The AI service ranks semantically; when it is unset, down or slow we use the
        # platform's own text search, and the buyer never sees which one answered.
        self.semantic_url = (semantic_url or "").rstrip("/")
        # The deployed AI service ranks a buyer's sentence against the listings we hand it.
        # The key is fetched per call; this client never keeps it.
        self.ai_search_url = (ai_search_url or "").rstrip("/")
        self.ai_key_provider = ai_key_provider
        self.ai_timeout = ai_timeout
        self._post = post or self._http_post
        # One buyer message runs the search several times (the relax ladder). The AI
        # answer does not change between those runs, so it is cached for a few seconds.
        self._ai_cache: dict[str, tuple[float, object]] = {}
        self.ai_cache_ttl = 30.0
        self.token = token
        self.timeout = timeout
        self.limit = max(1, int(limit))
        self.max_scan = max(1, int(max_scan))
        self._get = get or self._http_get

    # ------------------------------------------------------------------ http
    @staticmethod
    def _http_get(url: str, headers: dict, timeout: float) -> tuple[int, bytes]:
        req = urllib.request.Request(url, headers=headers, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.status, resp.read()
        except urllib.error.HTTPError as err:          # 4xx/5xx still carry a body
            return err.code, err.read() or b""

    @staticmethod
    def _http_post(url: str, payload: dict, headers: dict, timeout: float) -> tuple[int, bytes]:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(url, data=body, method="POST",
                                     headers={"Content-Type": "application/json", **headers})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.status, resp.read()
        except urllib.error.HTTPError as err:
            return err.code, err.read() or b""

    def semantic_payload(self, action: Mapping[str, Any], query: Mapping[str, Any]) -> dict:
        """The request the AI service's /ai/listing-search expects."""
        filters: dict[str, Any] = {}
        city = _text(action.get("city"))
        if city:
            filters["city"] = city
        condition = _text(action.get("condition"))
        if condition:
            filters["condition"] = condition
        max_price = _num(action.get("max_price"))
        if max_price is not None:
            filters["max_price"] = max_price
        quantity = action.get("quantity")
        if isinstance(quantity, Mapping):
            value, unit = _num(quantity.get("value")), _text(quantity.get("unit"))
            if value is not None:
                filters["min_quantity"] = value
                if unit:
                    filters["unit"] = unit
        return {"query": str(query.get("q") or ""), "top_k": self.limit, "filters": filters}

    def _semantic_rows(self, action: Mapping[str, Any],
                       query: Mapping[str, Any]) -> tuple[bool, list[dict]]:
        """(answered, rows). False means the service did not answer, so fall back silently."""
        if not self.semantic_url:
            return False, []
        try:
            status, body = self._post(self.semantic_url + "/ai/listing-search",
                                      self.semantic_payload(action, query),
                                      self._headers(), min(self.timeout, 3.0))
        except Exception:                                # refused, DNS, timeout: not the buyer's problem
            return False, []
        if status != 200:
            return False, []
        try:
            payload = json.loads(body.decode("utf-8") or "null")
        except (UnicodeDecodeError, json.JSONDecodeError):
            return False, []
        rows = payload.get("results") if isinstance(payload, Mapping) else None
        if not isinstance(rows, list):
            return False, []
        return True, [row for row in rows if isinstance(row, Mapping)]

    def _cached(self, key: str):
        hit = self._ai_cache.get(key)
        if hit is not None and (time.monotonic() - hit[0]) < self.ai_cache_ttl:
            return hit[1]
        return None

    def _remember(self, key: str, value):
        self._ai_cache[key] = (time.monotonic(), value)
        return value

    def _published_rows(self) -> list[dict] | None:
        """Every published listing they will show, in one page: their route has no paging."""
        cached = self._cached("listings")
        if cached is not None:
            return cached
        try:
            status, body = self._get(self.url_for({"sort": "newest"}), self._headers(),
                                     self.timeout)
        except Exception:
            return None
        if status != 200:
            return None
        try:
            payload = json.loads(body.decode("utf-8") or "null")
        except (UnicodeDecodeError, json.JSONDecodeError):
            return None
        rows = _rows(payload)
        return self._remember("listings", list(rows)) if rows is not None else None

    def _ai_search_rows(self, action: Mapping[str, Any],
                        query: Mapping[str, Any]) -> list[dict] | None:
        """Their listings, ranked by the AI service. None means it did not answer."""
        if not self.ai_search_url:
            return None
        text = _text(action.get("text")) or _text(query.get("q"))
        if not text:
            return None
        cached = self._cached("ai:" + text)
        if cached is not None:
            return cached
        rows = self._published_rows()
        if not rows:
            return None
        api_key = None
        if self.ai_key_provider is not None:
            try:
                api_key = self.ai_key_provider()
            except Exception:                        # a missing key is not the buyer's problem
                api_key = None
        from .ai_search import AiSearchClient, ordered_rows
        client = AiSearchClient(self.ai_search_url, timeout=self.ai_timeout,
                                top_k=self.limit, post=self._post)
        answer = client.search(text, rows, api_key=api_key, top_k=self.limit)
        if answer is None:
            return None
        # Exact matches are what the service stands behind. Only when it has none do we
        # offer its alternatives, and then the flow says they are a near miss.
        exact = answer.get("exact_listing_ids") or []
        ids = exact or (answer.get("alternative_listing_ids") or [])
        chosen = {"exact_listing_ids": ids, "alternative_listing_ids": []}
        return self._remember("ai:" + text, ordered_rows(chosen, rows))

    def _headers(self) -> dict:
        headers = {"Accept": "application/json"}
        if self.token:
            headers["Authorization"] = "Bearer " + self.token
        return headers

    # ----------------------------------------------------------------- query
    def build_query(self, action: Mapping[str, Any]) -> dict | None:
        """Query params for the action, or None when the bot gave nothing to search on."""
        if not isinstance(action, Mapping) or action.get("type") != "search_listings":
            return None
        term = _text(action.get("catalogue_item")) or _text(action.get("material"))
        if not term:
            return None
        query: dict[str, Any] = {"q": term}
        city = _text(action.get("city"))
        if city:
            query["city"] = city
        condition = _text(action.get("condition"))
        if condition:
            query["condition"] = condition
        max_price = _num(action.get("max_price"))
        if max_price is not None:
            query["maxPrice"] = int(max_price) if float(max_price).is_integer() else max_price
        query["sort"] = "newest"
        return query

    def url_for(self, query: Mapping[str, Any]) -> str:
        return self.base_url + "/api/listings?" + urllib.parse.urlencode(query)

    # ---------------------------------------------------------------- search
    def search(self, action: Mapping[str, Any]) -> SearchResult:
        query = self.build_query(action)
        if query is None:
            return SearchResult(
                status=STATUS_UNKNOWN_MATERIAL,
                detail="no material or catalogue item in the action",
            )
        ai_rows = self._ai_search_rows(action, query)
        if ai_rows is not None:
            return self._finish(ai_rows, query, action)
        answered, rows = self._semantic_rows(action, query)
        if answered:
            return self._finish(rows, query, action)
        try:
            status_code, body = self._get(self.url_for(query), self._headers(), self.timeout)
        except Exception as err:                        # connection refused, DNS, timeout
            return SearchResult(status=STATUS_UNAVAILABLE, query=query,
                                detail=f"{type(err).__name__}: {err}")
        if status_code in (401, 403):
            return SearchResult(status=STATUS_UNAVAILABLE, query=query,
                                detail=f"not authorized ({status_code})")
        if status_code >= 500:
            return SearchResult(status=STATUS_UNAVAILABLE, query=query,
                                detail=f"server error ({status_code})")
        if status_code != 200:
            return SearchResult(status=STATUS_UNAVAILABLE, query=query,
                                detail=f"unexpected status ({status_code})")
        try:
            payload = json.loads(body.decode("utf-8") or "null")
        except (UnicodeDecodeError, json.JSONDecodeError) as err:
            return SearchResult(status=STATUS_BAD_RESPONSE, query=query,
                                detail=f"not JSON: {type(err).__name__}")
        rows = _rows(payload)
        if rows is None:
            return SearchResult(status=STATUS_BAD_RESPONSE, query=query,
                                detail="no listing array in the response")
        return self._finish(rows, query, action)

    def _finish(self, rows: Iterable[Mapping[str, Any]], query: dict,
                action: Mapping[str, Any]) -> SearchResult:
        quantity = action.get("quantity")
        wanted = _num(quantity.get("value")) if isinstance(quantity, Mapping) else _num(quantity)
        wanted_unit = _text(quantity.get("unit")) if isinstance(quantity, Mapping) else None

        listings, dropped, scanned = [], 0, 0
        for row in rows:
            if scanned >= self.max_scan:                # hard cap: never score an unbounded page
                break
            scanned += 1
            item = normalize_listing(row, wanted_unit or None)
            if not item.title:
                continue
            if wanted:
                compare = _comparable(wanted, wanted_unit, item.unit)
                # Never compare numbers across units: 100 kilos is 0.1 ton, not 100 tons.
                if compare is not None:
                    if item.quantity_available is not None and item.quantity_available < compare:
                        dropped += 1
                        continue
                    if item.min_order is not None and item.min_order > compare:
                        dropped += 1
                        continue
            listings.append(item)
        if not listings:
            return SearchResult(status=STATUS_EMPTY, query=query, filtered_out=dropped,
                                detail="no listing matched" if not dropped else
                                       "every match was short on quantity or above the asked minimum order")
        return SearchResult(status=STATUS_OK, listings=listings[: self.limit],
                            query=query, filtered_out=dropped)
