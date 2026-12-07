"""Reference band for the Telegram demo, backed by pricing/src/price_engine.py.

It reports the published asking median for a slice. It does not say a price is fair.
"""
import csv
import math
import re
from pathlib import Path

from pricing.src.pricing_api import get_engine, DATA

_COND = {"جديد": "new", "هالك": "scrap"}
_CATEGORY = {"طوب أحمر": "طوب", "طوب أبيض": "طوب"}


MONTHS_AR = ("يناير", "فبراير", "مارس", "أبريل", "مايو", "يونيو", "يوليو",
             "أغسطس", "سبتمبر", "أكتوبر", "نوفمبر", "ديسمبر")


def format_as_of(iso):
    """'2026-11-25' -> '25 نوفمبر 2026'. Empty or unparseable input gives ''."""
    try:
        y, m, d = (int(x) for x in str(iso).split("-"))
        return f"{d} {MONTHS_AR[m - 1]} {y}"
    except Exception:  # noqa: BLE001 - a missing date must not break the card
        return ""


def refusal_note(reason):
    """Plain Arabic for why no price is shown. The engine's reason is English and internal."""
    r = str(reason or "")
    if "material" in r:
        return "لسه محتاج تأكيد الخامة منك قبل ما أقترح سعر."
    if "unit" in r:
        return "مفيش تقدير للوحدة دي، ومش هفترض وزنها."
    if "condition" in r:
        return "مفيش بيانات كفاية للحالة دي."
    if "splits" in r or "choose one" in r:
        return "الأسعار المنشورة للخامة دي مختلطة الأساس (جملة/ضريبة)، فمش هعرض رقم."
    if "row" in r:
        return "الأسعار المنشورة للخامة دي قليلة أوي، مش هعرض رقم من صف أو اتنين."
    if "covered" in r:
        return "مفيش أسعار منشورة للخامة دي عندي."
    return "محتاج بيانات أنسب عشان أقترح سعر موثوق."


def grade_from_text(material, condition, text):
    """An exact whole-word item name from the published data that appears in this ad."""
    category = _CATEGORY.get(material, material)
    cond = _COND.get(condition)
    if not category or not cond:
        return None
    eng = get_engine()
    items = {r.item for r in eng.rows if r.category == category and r.item}
    hits = [i for i in items if re.search(r"(?<!\w)" + re.escape(i) + r"(?!\w)", text)]
    hits = [i for i in hits if not any(i != j and i in j for j in hits)]
    return hits[0] if len(hits) == 1 else None


def estimate_reference(material, condition, location, quantity, quantity_unit=None,
                       grade=None, material_confirmed=True):
    if isinstance(quantity, bool) or not math.isfinite(float(quantity)) or float(quantity) <= 0:
        raise ValueError("quantity must be finite and positive")
    out = {"supported": False, "reason": None, "price_unit": quantity_unit,
           "fair_unit_price_egp": None, "fair_total_price_egp": None,
           "grade_used": None, "grade_is_default": grade is None, "band": None,
           "as_of": None}
    category = _CATEGORY.get(material, material)
    if not material_confirmed:
        out["reason"] = "material_assumed"
    elif condition not in _COND:
        out["reason"] = "condition_unknown_or_unsupported"
    elif not quantity_unit:
        out["reason"] = "quantity_unit_missing"
    if out["reason"]:
        return out
    est = get_engine().estimate(category, quantity_unit, item=grade, condition=_COND[condition])
    if est.status != "ok":
        out["reason"] = est.reason
        return out
    out.update(supported=True, fair_unit_price_egp=round(est.level, 2),
               fair_total_price_egp=round(est.level * float(quantity), 2),
               grade_used=grade, as_of=est.as_of,
               band={"p10_egp": est.p10, "p90_egp": est.p90, "rows": est.n_rows,
                     "sources": est.sources, "as_of": est.as_of})
    return out
