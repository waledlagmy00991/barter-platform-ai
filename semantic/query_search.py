"""A local stand-in for the deployed /ai/search, with the same request and response shape.

It ranks the listings the caller sends against the buyer's own sentence. When the e5 model
is installed it ranks semantically; when it is not, it ranks by shared words, so the local
stack runs with nothing downloaded. Nothing here talks to the network.
"""
from __future__ import annotations

import re
from typing import Any, Iterable, Mapping, Sequence

MASS_GRAMS = {"جرام": 1.0, "جم": 1.0, "كجم": 1000.0, "كيلو": 1000.0, "كيلوجرام": 1000.0,
              "طن": 1_000_000.0}
CONDITION_WORDS = {"خرده": "scrap", "خردة": "scrap", "سكراب": "scrap", "مستعمل": "used",
                   "جديد": "new", "جديده": "new", "جديدة": "new"}
CITIES = ["العاشر من رمضان", "القاهرة", "الجيزة", "الإسكندرية", "الاسكندرية", "أسوان", "اسوان",
          "طنطا", "الغربية", "الشرقية", "الدقهلية", "المنصورة", "أسيوط", "اسيوط", "بورسعيد",
          "السويس", "الأقصر", "الاقصر", "قنا", "سوهاج", "المنيا", "بنى سويف", "الفيوم",
          "كفر الشيخ", "دمياط", "البحيرة", "مطروح", "شرم الشيخ", "الغردقة", "العين السخنة"]
MATERIAL_FAMILIES = {
    "steel": ["حديد", "تسليح", "صاج", "كمر", "كمره", "زاويه", "ستيل", "steel", "rebar",
              "ipe", "hbeam", "مجرى"],
    "copper": ["نحاس", "صفر", "copper", "brass"],
    "aluminium": ["الومنيوم", "المونيوم", "كانز", "aluminum", "aluminium"],
    "wood": ["خشب", "كونتر", "mdf", "wood", "timber", "ابلاكاش"],
    "plastic": ["بلاستيك", "بلاستك", "مجروش", "pet", "plastic", "pp", "hdpe"],
}
CITY_ALIASES = {"القاهرة": ["cairo"], "الجيزة": ["giza"], "الإسكندرية": ["alexandria"],
                "الاسكندرية": ["alexandria"], "أسوان": ["aswan"], "اسوان": ["aswan"],
                "طنطا": ["tanta"], "المنصورة": ["mansoura"], "أسيوط": ["asyut"],
                "اسيوط": ["asyut"], "بورسعيد": ["portsaid", "port said"],
                "السويس": ["suez"], "الأقصر": ["luxor"], "الاقصر": ["luxor"],
                "قنا": ["qena"], "سوهاج": ["sohag"], "المنيا": ["minya"],
                "الفيوم": ["fayoum"], "دمياط": ["damietta"], "البحيرة": ["beheira"],
                "مطروح": ["matrouh"], "الغربية": ["gharbia"], "الشرقية": ["sharqia"],
                "الدقهلية": ["dakahlia"], "كفر الشيخ": ["kafr el sheikh"]}
STOPWORDS = {"عايز", "عاوز", "محتاج", "مطلوب", "ابحث", "عن", "من", "في", "على", "مع", "كام",
             "طن", "كجم", "كيلو", "كيلوجرام", "جرام", "الطن", "الكمية", "كمية", "سعر", "بسعر",
             "جنيه", "ألف", "الف", "ميزانيتي", "حد", "أقصى", "اقصى", "أقل", "اقل", "أكتر",
             "اكتر", "هو", "هي", "دلوقتي", "لو", "سمحت", "ممكن", "عندك", "عندكم", "فيه", "فية"}
_AR_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")
_QTY = re.compile(r"(\d+(?:[.,]\d+)?)\s*(طن|كجم|كيلو|كيلوجرام|جرام)", re.IGNORECASE)
_SIZE = re.compile(r"(\d+(?:[.,]\d+)?)\s*(مم|سم|مللي|بوصة|بوصه|متر|م2|مم2)")
_SIZE_UNITS = {"مم": 1.0, "مللي": 1.0, "مم2": 1.0, "سم": 10.0, "بوصة": 25.4, "بوصه": 25.4,
               "متر": 1000.0}
_BUDGET = re.compile(r"(?:ميزانيتي|ميزانية|بحد أقصى|اقصى|أقصى|أقل من|اقل من|مش أكتر من|مش اكتر من)"
                     r"\s*(\d+(?:[.,]\d+)?)\s*(ألف|الف|k)?", re.IGNORECASE)


def _normalize(text: str) -> str:
    text = (text or "").translate(_AR_DIGITS).replace("أ", "ا").replace("إ", "ا")
    text = text.replace("آ", "ا").replace("ى", "ي").replace("ة", "ه")
    return re.sub(r"\s+", " ", text.lower()).strip()


def _num(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def parse_query(text: str) -> dict:
    """What the sentence says: material words, quantity, unit, city, condition, ceiling."""
    raw = (text or "").translate(_AR_DIGITS)
    normalized = _normalize(raw)
    parsed: dict[str, Any] = {}

    quantity = _QTY.search(normalized)
    if quantity:
        parsed["quantity"] = float(quantity.group(1).replace(",", "."))
        parsed["unit"] = quantity.group(2)

    budget = _BUDGET.search(normalized)
    if budget:
        ceiling = float(budget.group(1).replace(",", "."))
        if budget.group(2):
            ceiling *= 1000.0
        parsed["max_price"] = ceiling

    for word, condition in CONDITION_WORDS.items():
        if word in normalized:
            parsed["condition"] = condition
            break

    for city in CITIES:
        if _normalize(city) in normalized:
            parsed["city"] = city
            break

    family = family_of(normalized)
    if family:
        parsed["family"] = family

    size = _SIZE.search(normalized)
    if size:
        parsed["size"] = {"value": float(size.group(1).replace(",", ".")) *
                                   _SIZE_UNITS.get(size.group(2), 1.0),
                          "unit": "mm",
                          "text": size.group(0)}

    material = [token for token in normalized.split()
                if token not in STOPWORDS and not token.isdigit() and len(token) > 1
                and token not in ("مم", "سم", "مللي", "بوصه", "بوصة", "متر", "م2", "مم2")]
    if material:
        parsed["material"] = " ".join(material[:4])
    return parsed


def _comparable(value: float, unit: str | None, row_unit: str | None) -> float | None:
    if not unit or not row_unit:
        return None
    if unit == row_unit:
        return value
    left, right = MASS_GRAMS.get(unit), MASS_GRAMS.get(row_unit)
    if left and right:
        return value * left / right
    return None


def _document(row: Mapping[str, Any]) -> str:
    bits = [str(row.get("title") or ""), str(row.get("category") or ""),
            str(row.get("condition") or ""), str(row.get("city") or ""),
            str(row.get("governorate") or ""), str(row.get("description") or ""),
            str(row.get("specifications") or "")]
    return " | ".join(bit for bit in bits if bit)


def _tokens(text: str) -> set[str]:
    out = set()
    for token in _normalize(text).split():
        if len(token) > 1 and token not in STOPWORDS:
            out.add(token[2:] if token.startswith("ال") and len(token) > 4 else token)
    return out


def _lexical_scores(query: str, listings: Sequence[Mapping[str, Any]]) -> list[float]:
    wanted = _tokens(query)
    scores = []
    for row in listings:
        tokens = _tokens(_document(row))
        shared = len(wanted & tokens)
        scores.append(shared / (len(wanted) or 1))
    return scores


def _semantic_scores(query: str, listings: Sequence[Mapping[str, Any]], embedder) -> list[float]:
    query_vector = embedder.embed_queries([query])[0]
    matrix = embedder.embed_passages([_document(row) for row in listings])
    return [float(score) for score in (matrix @ query_vector)]


def row_sizes(row: Mapping[str, Any]) -> set[float]:
    """Every numeric size the listing states, in millimetres."""
    text = " ".join(str(row.get(key) or "") for key in
                    ("title", "description", "specifications"))
    return {float(match.group(1).replace(",", ".")) * _SIZE_UNITS.get(match.group(2), 1.0)
            for match in _SIZE.finditer(_normalize(text).replace("مم2", "مم"))}


def family_of(text: str) -> str | None:
    """Which material family the words name, or None when they name none of them."""
    normalized = _normalize(text)
    for family, words in MATERIAL_FAMILIES.items():
        if any(word in normalized for word in words):
            return family
    return None


def row_family(row: Mapping[str, Any]) -> str | None:
    return family_of(" ".join(str(row.get(key) or "") for key in
                              ("category", "title", "description")))


def _city_matches(city: str, row: Mapping[str, Any]) -> bool:
    """Arabic query against a row whose city may be written in English."""
    wanted = {_normalize(city)} | {_normalize(alias) for alias in CITY_ALIASES.get(city, [])}
    for key in ("city", "governorate"):
        value = _normalize(str(row.get(key) or ""))
        if value and any(word in value or value in word for word in wanted):
            return True
    return False


def _passes(row: Mapping[str, Any], parsed: Mapping[str, Any]) -> tuple[bool, str | None]:
    """(fits, which filter dropped it)."""
    wanted_family = parsed.get("family")
    if wanted_family:
        actual = row_family(row)
        # Copper is not aluminium: a different family is never an exact match.
        if actual and actual != wanted_family:
            return False, "material"
    size = parsed.get("size")
    if size:
        stated = row_sizes(row)
        # A size the buyer named must match a size the listing states. A listing that
        # states no size at all cannot be confirmed, so it is offered as an alternative.
        if not stated or size["value"] not in stated:
            return False, "size"
    city = parsed.get("city")
    if city and not _city_matches(city, row):
        return False, "city"
    condition = parsed.get("condition")
    if condition and str(row.get("condition") or "").lower() != condition:
        return False, "condition"
    ceiling = parsed.get("max_price")
    if ceiling is not None:
        price = _num(row.get("price"))
        if price is None or price > float(ceiling):
            return False, "price"
    quantity = parsed.get("quantity")
    if quantity is not None:
        wanted = _comparable(float(quantity), parsed.get("unit"), row.get("unit"))
        if wanted is not None:
            available = _num(row.get("availableQuantity"))
            minimum = _num(row.get("minimumOrderQuantity"))
            if available is not None and available < wanted:
                return False, "quantity"
            if minimum is not None and minimum > wanted:
                return False, "quantity"
    return True, None


def search_listings(query: str, listings: Iterable[Mapping[str, Any]], top_k: int = 20,
                    embedder=None) -> dict:
    rows = [row for row in listings if isinstance(row, Mapping) and row.get("id")]
    parsed = parse_query(query)
    if embedder is not None and rows:
        scores = _semantic_scores(query, rows, embedder)
        resolved_by = "local-semantic"
    else:
        scores = _lexical_scores(query, rows)
        resolved_by = "local-lexical"

    size = parsed.get("size")
    if size:
        # A stated size that matches is a strong signal, above raw text similarity.
        for index, row in enumerate(rows):
            if size["value"] in row_sizes(row):
                scores[index] = scores[index] + 1.0
    order = sorted(range(len(rows)), key=lambda i: -scores[i])
    exact: list[dict] = []
    alternatives: list[dict] = []
    dropped_by: str | None = None
    for i in order:
        row = rows[i]
        fits, reason = _passes(row, parsed)
        entry = {"id": str(row.get("id")), "title": row.get("title"),
                 "price": _num(row.get("price")), "unit": row.get("unit"),
                 "city": row.get("city"), "condition": row.get("condition"),
                 "score": round(float(scores[i]), 4)}
        if fits:
            if len(exact) < top_k:
                exact.append(entry)
        elif len(alternatives) < top_k:
            alternatives.append(entry)
            dropped_by = dropped_by or reason

    return {
        "status": "MATCH_FOUND" if exact else "NO_EXACT_MATCH",
        "query": query,
        "parsed": parsed,
        "exact_listing_ids": [entry["id"] for entry in exact],
        "alternative_listing_ids": [entry["id"] for entry in alternatives],
        "results": exact,
        "alternatives": alternatives,
        "alt_reason": dropped_by,
        "missing_demand": None,
        "resolved_by": resolved_by,
        "api_status": None,
        "api_error": None,
        "learned": False,
        "learned_count": 0,
        "missing_count": 0,
    }
