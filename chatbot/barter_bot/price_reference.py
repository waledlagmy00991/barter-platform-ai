"""price_reference.py v3 — rule-based published-asking-price reference, barter-platform-ai.

NOT a trained model. NOT a fair-value judge. Answers one narrow question:
"is this asking price inside the PUBLISHED range for the same item/unit/tier/tax/geography/condition?"
Anything it cannot match exactly, it refuses. Verdict language is neutral by contract:
position vs published asking ranges only; never "fair", never "overpriced".

Hard rules:
- condition is REQUIRED and explicit: "new"/"جديد" only. None/empty/other (used, مستعمل...)
  abstains. Scrap-dealer guide rows are never eligible under new; under "scrap"/"خردة"
  they yield a GUIDE-ONLY range, never a position verdict (no verified coverage exists).
- Price must be finite and positive.
- category/item must be non-empty; if the item substring resolves to more than one
  distinct item, abstain (listing them, with count) unless `spec` disambiguates to one.
- tier/tax/geography: if the caller does not choose and the slice spans >1 value, abstain.
  Known and unknown VAT treatments never combine into one range.
- approx/estimate rows are EXCLUDED from verdict math even when stated rows exist;
  the dropped count is reported. They never produce verdicts alone either.
- Age uses date_collected when present, else date_observed. as_of and max_age_days must
  be given together; invalid as_of abstains (never crashes). Rows with unparseable or
  future-dated effective dates are dropped from age-filtered queries and counted.
- Units normalize through a small explicit alias map of true equivalents only.
"""
import csv
import math
import re
from dataclasses import dataclass, field
from datetime import date

STALE_MARKERS = {"stale", "قديم"}
NON_ALERT_PRECISION = {"approx", "estimate"}
CONDITION_NEW = {"new", "جديد"}
CONDITION_SCRAP = {"scrap", "خردة"}

UNIT_ALIASES = {
    "طن": "طن", "ton": "طن",
    "متر مكعب": "متر مكعب", "م³": "متر مكعب", "m³": "متر مكعب", "m3": "متر مكعب",
    "متر مربع": "متر مربع", "م²": "متر مربع", "m²": "متر مربع", "m2": "متر مربع",
    "كجم": "كجم", "كيلو": "كجم", "kg": "كجم",
    "متر طولي": "متر طولي", "م.ط": "متر طولي", "linear m": "متر طولي",
    "ألف طوبة": "ألف طوبة", "البالتة": "البالتة", "العبوة": "العبوة",
    "لوح": "لوح", "سبيكة": "سبيكة", "لفة": "لفة",
}

AR_MONTHS = {"يناير": 1, "فبراير": 2, "مارس": 3, "أبريل": 4, "مايو": 5, "يونيو": 6,
             "يوليو": 7, "أغسطس": 8, "سبتمبر": 9, "أكتوبر": 10, "نوفمبر": 11, "ديسمبر": 12}
EN_MONTHS = {"jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
             "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12}


def canon_unit(u):
    return UNIT_ALIASES.get((u or "").strip(), (u or "").strip())


def parse_date(text):
    """Parse ISO, '31 Oct 2026', or '31 أكتوبر 2026'. Return date or None."""
    if not text:
        return None
    text = text.strip()
    try:
        return date.fromisoformat(text)
    except ValueError:
        pass
    m = re.match(r"^(\d{1,2})\s+(\S+)\s+(\d{4})$", text)
    if m:
        d, mon, y = int(m.group(1)), m.group(2), int(m.group(3))
        mm = AR_MONTHS.get(mon) or EN_MONTHS.get(mon[:3].lower())
        if mm:
            try:
                return date(y, mm, d)
            except ValueError:
                return None
    return None


@dataclass
class Row:
    category: str
    item: str
    spec: str
    unit: str
    low: float
    high: float
    tier: str
    tax_flag: str
    tax_source: str
    precision: str
    geography: str
    condition_class: str
    date_observed: str
    date_collected: str
    source: str
    url: str
    stale: bool = False

    @property
    def effective_date(self):
        """Collection date when known, else observation date; None if unparseable."""
        return parse_date(self.date_collected) or parse_date(self.date_observed)


def load(paths):
    rows = []
    for p in paths:
        with open(p, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                rows.append(Row(
                    category=r["category"], item=r["item_ar"], spec=r.get("spec", ""),
                    unit=canon_unit(r["unit"]),
                    low=float(r["price_low_egp"]), high=float(r["price_high_egp"]),
                    tier=r.get("tier", ""), tax_flag=r.get("tax_flag", "unknown"),
                    tax_source=r.get("tax_source", "not stated"),
                    precision=r.get("precision", "stated"),
                    geography=r.get("geography", "Egypt-unspecified"),
                    condition_class=r.get("condition_class", "new-guide"),
                    date_observed=r.get("date_observed", ""),
                    date_collected=r.get("date_collected", ""),
                    source=r.get("source_name", ""), url=r.get("source_url", ""),
                    stale=(r.get("stale_flag", "") in STALE_MARKERS),
                ))
    return rows


@dataclass
class Verdict:
    status: str   # within_published_range | above_published_range | below_published_range | guide_only | abstain
    reason: str
    ref_low: float | None = None
    ref_high: float | None = None
    n_rows: int = 0
    n_dropped_estimate: int = 0
    n_dropped_age: int = 0
    sources: list = field(default_factory=list)
    tiers_used: list = field(default_factory=list)
    tax_used: list = field(default_factory=list)
    tax_provenance: list = field(default_factory=list)
    geography_used: list = field(default_factory=list)
    dates_used: list = field(default_factory=list)


def _match(rows, category, item, unit, spec):
    if not category or not category.strip():
        return None, "category must be non-empty"
    if not item or not item.strip():
        return None, "item must be non-empty"
    cat_hits = [r for r in rows if category in r.category]
    if not cat_hits:
        return None, "no coverage for category"
    item_hits = [r for r in cat_hits if item in r.item or item in r.spec]
    if not item_hits:
        return None, "no coverage for item"
    distinct = sorted({r.item for r in item_hits})
    if len(distinct) > 1 and not (spec and spec.strip()):
        exact = sorted({r.item for r in item_hits if r.item == item})
        if len(exact) == 1:
            item_hits = [r for r in item_hits if r.item == item]
            specs = sorted({r.spec for r in item_hits})
            if len(specs) > 1:
                return None, (f"item {item!r} matches one listed item exactly but spans "
                              f"{len(specs)} distinct specs {specs[:8]}; pass spec to resolve")
    distinct = sorted({r.item for r in item_hits})
    if len(distinct) > 1:
        if spec and spec.strip():
            narrowed = [r for r in item_hits if spec in r.spec or spec in r.item]
            narrowed_distinct = sorted({r.item for r in narrowed})
            if len(narrowed_distinct) == 1:
                item_hits = narrowed
            else:
                return None, (f"item ambiguous: matches {len(narrowed_distinct)} distinct items "
                              f"{narrowed_distinct[:8]} even after spec filter")
        else:
            return None, (f"item ambiguous: matches {len(distinct)} distinct items "
                          f"{distinct[:8]}; pass spec to resolve")
    unit_hits = [r for r in item_hits if r.unit == canon_unit(unit)]
    if not unit_hits:
        return None, f"unit mismatch: reference uses {sorted({r.unit for r in item_hits})}"
    return unit_hits, ""


def reference_range(rows, category, item, unit, spec=None, tier=None, tax=None,
                    geography=None, condition=None, as_of=None, max_age_days=None):
    """Return (rows_for_verdict, guide_rows, dropped_counts, abstain_reason)."""
    dropped = {"estimate": 0, "age": 0, "no_date": 0, "future": 0}

    if condition is None or not str(condition).strip():
        return [], [], dropped, ("condition unspecified: published references are new-material "
                                 "asking prices; pass condition='new' explicitly, or 'scrap' "
                                 "for guide-only scrap ranges")
    cond = str(condition).strip().lower()
    if cond in CONDITION_NEW:
        eligible = [r for r in rows if r.condition_class != "scrap"]
        guide_only = False
    elif cond in CONDITION_SCRAP:
        eligible = [r for r in rows if r.condition_class == "scrap"]
        guide_only = True
    else:
        return [], [], dropped, (f"condition '{condition}' has no verified reference: published "
                                 "prices cover new material (and coarse scrap guides) only")

    sel0, reason = _match(eligible, category, item, unit, spec)
    if sel0 is None:
        return [], [], dropped, reason

    if geography is None:
        geos = sorted({r.geography for r in sel0})
        if len(geos) > 1:
            return [], [], dropped, f"geography unspecified and mixed: available {geos}"
    else:
        sel0 = [r for r in sel0 if r.geography == geography]
        if not sel0:
            return [], [], dropped, f"geography not covered for this selection"

    if tier is None:
        tiers = sorted({r.tier for r in sel0})
        if len(tiers) > 1:
            return [], [], dropped, f"tier unspecified and ambiguous: available {tiers}"
    else:
        sel0 = [r for r in sel0 if r.tier == tier]
        if not sel0:
            return [], [], dropped, "tier mismatch for this selection"

    if tax is None:
        taxes = sorted({r.tax_flag for r in sel0})
        known = [t for t in taxes if t != "unknown"]
        if len(known) > 1 or (known and "unknown" in taxes):
            return [], [], dropped, f"tax treatment unspecified and slice is mixed: {taxes}"
    else:
        sel0 = [r for r in sel0 if r.tax_flag == tax]
        if not sel0:
            return [], [], dropped, "tax slice mismatch for this selection"

    if (as_of is None) != (max_age_days is None):
        return [], [], dropped, "as_of and max_age_days must be provided together"
    if max_age_days is not None and (isinstance(max_age_days, bool)
                                     or not isinstance(max_age_days, int)
                                     or max_age_days < 0):
        return [], [], dropped, "max_age_days must be a non-bool integer >= 0"
    if as_of is not None:
        anchor = parse_date(as_of)
        if anchor is None:
            return [], [], dropped, f"invalid as_of date: {as_of!r}"
        cutoff = anchor.toordinal() - max_age_days
        kept = []
        for r in sel0:
            ed = r.effective_date
            if ed is None:
                dropped["no_date"] += 1
            elif ed.toordinal() > anchor.toordinal():
                dropped["future"] += 1
            elif ed.toordinal() < cutoff:
                dropped["age"] += 1
            else:
                kept.append(r)
        sel0 = kept
        if not sel0:
            return [], [], dropped, ("all reference rows outside age window "
                                     f"(dropped: {dropped})")

    stated = []
    guide = []
    for r in sel0:
        if r.precision in NON_ALERT_PRECISION:
            dropped["estimate"] += 1
            guide.append(r)
        elif r.stale:
            guide.append(r)  # source-stale: visible as guide, never verdict
        else:
            stated.append(r)
    return stated, guide, dropped, ""


def _common(sel):
    return dict(sources=sorted({r.source for r in sel}),
                n_rows=len(sel),
                tiers_used=sorted({r.tier for r in sel}),
                tax_used=sorted({r.tax_flag for r in sel}),
                tax_provenance=sorted({r.tax_source for r in sel}),
                geography_used=sorted({r.geography for r in sel}),
                dates_used=sorted(str(r.effective_date) for r in sel))


def check_price(rows, category, item, unit, price, spec=None, tier=None, tax=None,
                geography=None, condition=None, as_of=None, max_age_days=None,
                alert_band=0.0):
    if not isinstance(price, (int, float)) or isinstance(price, bool) \
            or not math.isfinite(price) or price <= 0:
        return Verdict("abstain", f"invalid price: {price!r} (must be finite and positive)")
    stated, guide, dropped, reason = reference_range(
        rows, category, item, unit, spec, tier, tax, geography, condition, as_of, max_age_days)
    if not stated:
        if guide and reason == "":
            lo, hi = min(r.low for r in guide), max(r.high for r in guide)
            return Verdict("guide_only",
                           f"guide-only range {lo}-{hi} ({len(guide)} approx/estimate/stale rows); "
                           f"no position verdict permitted",
                           lo, hi, n_dropped_estimate=dropped["estimate"],
                           n_dropped_age=dropped["age"] + dropped["no_date"] + dropped["future"],
                           **_common(guide))
        return Verdict("abstain", reason or "no usable reference rows",
                       n_dropped_estimate=dropped["estimate"],
                       n_dropped_age=dropped["age"] + dropped["no_date"] + dropped["future"])
    if stated and all(r.condition_class == "scrap" for r in stated):
        # scrap coverage is guide-only regardless of precision
        allg = stated + guide
        lo, hi = min(r.low for r in allg), max(r.high for r in allg)
        return Verdict("guide_only",
                       f"scrap guide-only range {lo}-{hi}; no position verdict for scrap",
                       lo, hi, n_dropped_estimate=dropped["estimate"], **_common(allg))
    lo, hi = min(r.low for r in stated), max(r.high for r in stated)
    extra = f" [excluded from verdict: {dropped['estimate']} approx/estimate rows]" \
        if dropped["estimate"] else ""
    common = _common(stated)
    common["n_dropped_estimate"] = dropped["estimate"]
    common["n_dropped_age"] = dropped["age"] + dropped["no_date"] + dropped["future"]
    if price > hi * (1 + alert_band):
        return Verdict("above_published_range",
                       f"{price} above published asking range top {hi}{extra}", lo, hi, **common)
    if price < lo * (1 - alert_band):
        return Verdict("below_published_range",
                       f"{price} below published asking range floor {lo}{extra}", lo, hi, **common)
    return Verdict("within_published_range",
                   f"{price} within published asking range {lo}-{hi}{extra}", lo, hi, **common)
