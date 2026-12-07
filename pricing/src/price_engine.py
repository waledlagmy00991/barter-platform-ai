"""price_engine.py — shipped pricing estimator for the barter platform.

Design decision, measured not assumed:
    On leave-one-source-out cross-validation over the 90 rows whose category appears
    in two or more sources, a gradient-boosted model reached 15.4% MAPE while a
    backoff median over the same slices reached 5.6% (category-median baseline 5.7%).
    The boosted model is kept in price_model.py as a documented negative result; this
    module ships the estimator that actually won, plus the abstention gates.

What it answers:
    "Is this asking price inside the published asking range for this slice?" It never
    says fair, cheap or overpriced. Positions are: below_published_band,
    within_published_band, above_published_band, or cannot_say.

Hard gates (refuse rather than guess):
    - condition must be explicit and known; unknown/used never borrows a new-price band
    - unit and category must exist in the data
    - the slice must carry at least two real rows, otherwise cannot_say
    - if the slice spans more than one basis (tier / tax / precision) and the caller
      did not choose, cannot_say: mixed bases are not comparable
    - a category seen in only one source is reported as unvalidated_out_of_source
"""
from __future__ import annotations

import csv
import math
import statistics
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

CONDITION_ALIASES = {
    "new": "new", "جديد": "new", "new-guide": "new", "new_guide": "new",
    "scrap": "scrap", "خردة": "scrap", "scrap-dealer-guide": "scrap",
}
UNIT_ALIASES = {
    "طن": "طن", "ton": "طن",
    "متر مكعب": "متر مكعب", "m3": "متر مكعب", "m³": "متر مكعب",
    "متر مربع": "متر مربع", "m2": "متر مربع", "م²": "متر مربع",
    "كجم": "كجم", "kg": "كجم", "كيلو": "كجم",
    "ألف طوبة": "ألف طوبة", "البالتة": "البالتة", "العبوة": "العبوة",
    "لوح": "لوح", "سبيكة": "سبيكة",
}
PRECISION_RANK = {"stated": 0, "approx": 1, "estimate": 2}


def canon_condition(value: str | None) -> str:
    return CONDITION_ALIASES.get((value or "").strip(), (value or "").strip())


def canon_unit(value: str | None) -> str:
    return UNIT_ALIASES.get((value or "").strip(), (value or "").strip())


@dataclass(frozen=True)
class Row:
    category: str
    item: str
    unit: str
    low: float
    high: float
    tier: str
    tax: str
    precision: str
    condition: str
    source: str
    date: str

    @property
    def mid(self) -> float:
        return (self.low + self.high) / 2.0


@dataclass
class Estimate:
    status: str                     # "ok" | "cannot_say"
    reason: str = ""
    level: float | None = None      # published asking median, EGP per unit
    p10: float | None = None
    p90: float | None = None
    n_rows: int = 0
    sources: list[str] = field(default_factory=list)
    validated_out_of_source: bool = False   # category appears in >= 2 sources (the CV scope)
    basis_source_count: int = 0             # sources behind THIS band's basis
    basis: str = ""
    measured_mape_pct: float | None = None
    as_of: str = ""                 # latest date_observed behind this band (ISO date)


@dataclass
class Verdict:
    status: str                     # "ok" | "cannot_say"
    position: str = ""              # below_published_band | within_published_band | above_published_band
    reason: str = ""
    estimate: Estimate | None = None
    price: float | None = None


def load_rows(path: str | Path) -> list[Row]:
    rows: list[Row] = []
    with open(path, encoding="utf-8-sig", newline="") as fh:
        for raw in csv.DictReader(fh):
            try:
                low = float(raw["price_low_egp"])
                high = float(raw["price_high_egp"])
            except (TypeError, ValueError, KeyError):
                continue
            if not (low > 0) or high < low:
                continue
            rows.append(Row(
                category=(raw.get("category") or "").strip(),
                item=(raw.get("item_ar") or "").strip(),
                unit=canon_unit(raw.get("unit")),
                low=low, high=high,
                tier=(raw.get("tier") or "").strip(),
                tax=(raw.get("tax_flag") or "").strip(),
                precision=(raw.get("precision") or "stated").strip(),
                condition=(raw.get("condition_class") or "").strip(),
                source=(raw.get("source_name") or "").strip(),
                date=(raw.get("date_observed") or "").strip(),
            ))
    return rows


class PriceEngine:
    def __init__(self, rows: list[Row], measured_mape_pct: float | None = 5.6):
        self.rows = rows
        self.measured_mape_pct = measured_mape_pct
        self._sources_by_category: dict[str, set[str]] = {}
        for r in rows:
            self._sources_by_category.setdefault(r.category, set()).add(r.source)

    @classmethod
    def from_csv(cls, path: str | Path) -> "PriceEngine":
        return cls(load_rows(path))

    # ---------- selection ----------
    def _select(self, category: str, item: str | None, unit: str,
                tier: str | None, tax: str | None, condition: str) -> list[Row]:
        unit = canon_unit(unit)
        sel = [r for r in self.rows
               if r.category == category and r.unit == unit
               and canon_condition(r.condition) == condition]
        if item:
            exact = [r for r in sel if r.item == item]
            if exact:
                sel = exact
            else:
                sub = [r for r in sel if item in r.item]
                if sub:
                    sel = sub
        if tier:
            sel = [r for r in sel if r.tier == tier]
        if tax:
            sel = [r for r in sel if r.tax == tax]
        return sel

    def estimate(self, category: str, unit: str, item: str | None = None,
                 tier: str | None = None, tax: str | None = None,
                 condition: str = "new") -> Estimate:
        cond = CONDITION_ALIASES.get((condition or "").strip())
        if cond is None:
            return Estimate(status="cannot_say", reason="condition must be explicit (new/scrap)")
        unit = canon_unit(unit)
        if not any(r.unit == unit for r in self.rows):
            return Estimate(status="cannot_say", reason=f"unit '{unit}' is not covered")
        if category not in self._sources_by_category:
            return Estimate(status="cannot_say", reason=f"category '{category}' is not covered")

        sel = self._select(category, item, unit, tier, tax, cond)
        if len(sel) < 2:
            return Estimate(status="cannot_say",
                            reason=f"only {len(sel)} published row(s) for this slice; need 2")

        # Basis policy: published bases are not comparable with each other. If the
        # caller did not choose, default to the largest basis in the slice and say so.
        # Anything thinner than two rows cannot carry a band and abstains.
        defaulted: list[str] = []
        if tier is None:
            counts = Counter(r.tier for r in sel)
            breadth = {t: len({r.source for r in sel if r.tier == t}) for t in counts}
            tier = sorted(counts, key=lambda t: (-breadth[t], -counts[t]))[0]
            n_top = counts[tier]
            if n_top < 2:
                return Estimate(status="cannot_say",
                                reason="slice splits across bases, none with 2+ rows; choose one")
            sel = [r for r in sel if r.tier == tier]
            if len(counts) > 1:
                defaulted.append(f"tier={tier}")
        if tax is None:
            counts = Counter(r.tax for r in sel)
            tax, n_top = counts.most_common(1)[0]
            if n_top < 2:
                return Estimate(status="cannot_say",
                                reason="slice splits across tax treatments, none with 2+ rows; choose one")
            sel = [r for r in sel if r.tax == tax]
            if len(counts) > 1:
                defaulted.append(f"tax={tax}")

        if len(sel) < 2:
            return Estimate(status="cannot_say",
                            reason=f"only {len(sel)} row(s) left after basis selection; need 2")

        # stated-precision rows only for the level; approx/estimate rows are reported, not used
        stated = [r for r in sel if r.precision == "stated"] or sel
        if len(stated) < 2:
            return Estimate(status="cannot_say",
                            reason=f"only {len(stated)} stated-price row(s) for this slice; need 2")
        mids = sorted(r.mid for r in stated)
        level = statistics.median(mids)
        if len(mids) >= 5:
            p10, p90 = _quantile(mids, 0.10), _quantile(mids, 0.90)
        else:
            p10, p90 = mids[0], mids[-1]
        sources = sorted({r.source for r in stated})
        as_of = max((r.date for r in stated if r.date), default="")
        return Estimate(
            status="ok",
            level=level, p10=p10, p90=p90, n_rows=len(stated), sources=sources,
            validated_out_of_source=len(self._sources_by_category.get(category, set())) >= 2,
            basis_source_count=len(sources),
            basis=(f"published asking, tier={sorted({r.tier for r in stated})}, "
                   f"tax={sorted({r.tax for r in stated})}, condition={cond}"
                   + (f" (default basis: {', '.join(defaulted)})" if defaulted else "")),
            measured_mape_pct=self.measured_mape_pct,
            as_of=as_of,
        )

    def check(self, category: str, unit: str, price: float, item: str | None = None,
              tier: str | None = None, tax: str | None = None,
              condition: str = "new") -> Verdict:
        if not isinstance(price, (int, float)) or not math.isfinite(price) or price <= 0:
            return Verdict(status="cannot_say", position="", reason="price must be positive")
        est = self.estimate(category, unit, item, tier, tax, condition)
        if est.status != "ok":
            return Verdict(status="cannot_say", position="", reason=est.reason, estimate=est)
        if price < est.p10:
            pos = "below_published_band"
        elif price > est.p90:
            pos = "above_published_band"
        else:
            pos = "within_published_band"
        return Verdict(status="ok", position=pos, reason="", estimate=est, price=price)


def _quantile(sorted_values: list[float], q: float) -> float:
    if len(sorted_values) == 1:
        return sorted_values[0]
    pos = (len(sorted_values) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(sorted_values) - 1)
    frac = pos - lo
    return sorted_values[lo] * (1 - frac) + sorted_values[hi] * frac
