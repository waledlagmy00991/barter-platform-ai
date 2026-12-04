"""listing_check.py — fail-closed input/output contract around price_reference.py.

Input: a listing dict. Required keys: category, item, unit, price, condition.
Optional: spec, tier, tax, geography, as_of, max_age_days.
Unknown keys are rejected (no silent ignore). Output: dict with status, reason and,
for any range, a single `display` string that carries the range TOGETHER WITH tier,
tax, geography, transport, source date, precision and the published-asking caveat.
No range is returned outside `display`; abstain results carry no range at all.
Not a trained model, not a fair-value judge.
"""
from . import price_reference as pr

REQUIRED = ("category", "item", "unit", "price", "condition")
OPTIONAL = ("spec", "tier", "tax", "geography", "as_of", "max_age_days")
TRANSPORT_MARKERS = {
    "تسليم أرض المصنع": "ex-factory (transport excluded)",
    "تسليم أرض المخزن": "ex-warehouse (transport excluded)",
    "بالمصنع": "ex-factory (transport excluded)",
    "تسليم موقع": "delivered to site (transport included)",
    "شامل النقل": "transport included",
    "بدون نقل": "transport excluded",
}
CAVEAT = "published asking range from news/guide sources; not a transaction price, not a fair-value judgment"


def transport_of(specs):
    found = sorted({v for s in specs for k, v in TRANSPORT_MARKERS.items() if k in s})
    if not found:
        return "transport treatment not stated"
    return " / ".join(found)


def _abstain(reason):
    return {"status": "abstain", "reason": reason, "display": None}


def check_listing(rows, listing):
    if not isinstance(listing, dict):
        return _abstain("listing must be a dict")
    unknown = sorted(set(listing) - set(REQUIRED) - set(OPTIONAL))
    if unknown:
        return _abstain(f"unsupported listing fields: {unknown}")
    missing = [k for k in REQUIRED if listing.get(k) in (None, "")]
    if missing:
        return _abstain(f"missing required fields: {missing}")
    for k in ("category", "item", "unit", "condition"):
        if not isinstance(listing[k], str):
            return _abstain(f"{k} must be text")
    kw = {k: listing.get(k) for k in OPTIONAL}
    v = pr.check_price(rows, listing["category"], listing["item"], listing["unit"],
                       listing["price"], condition=listing["condition"], **kw)
    if v.status == "abstain":
        return _abstain(v.reason)
    stated, guide, _, _ = pr.reference_range(
        rows, listing["category"], listing["item"], listing["unit"], kw["spec"], kw["tier"],
        kw["tax"], kw["geography"], listing["condition"], kw["as_of"], kw["max_age_days"])
    used = stated + guide if v.status == "guide_only" else stated
    if not used:
        return _abstain("no rows to display")
    tx = transport_of([r.spec for r in used])
    display = (f"{v.reason} | tier: {', '.join(v.tiers_used)} | tax: {', '.join(v.tax_used)} "
               f"({', '.join(v.tax_provenance)}) | geography: {', '.join(v.geography_used)} "
               f"| transport: {tx} | source dates: {', '.join(v.dates_used)} "
               f"| sources: {len(v.sources)} | {CAVEAT}")
    if v.status == "guide_only":
        display += " | GUIDE ONLY: approximate/estimate/scrap, no position verdict"
    return {"status": v.status, "reason": v.reason, "display": display}
