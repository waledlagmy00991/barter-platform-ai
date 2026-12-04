"""Retrieval over the published-price corpus (TF-IDF cosine over word + character n-grams).

resolve() returns one of three outcomes, never a guess:
  answer   - one catalogue item matched with enough evidence
  clarify  - the query names a category or several near-equal items; options are returned
  abstain  - nothing in the catalogue matches well enough, or the unit is not one the item is priced in
"""
import csv
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field

from . import price_reference as pr
from .entities import STOPWORDS, UNIT_SURFACE
from .textnorm import normalize, strip_al

MIN_SCORE = 0.30        # below this the best item is not trusted (tuned on dev queries only)
CLARIFY_RATIO = 0.85    # items within this fraction of the best score count as "equally good"
STOP = {strip_al(w) for w in STOPWORDS} | {"ب", "ل", "و"}


KEEP_UNIT_WORDS = {"طوب", "سبيكه", "لوح", "لفات", "لفه"}  # also a material word


# colloquial names for catalogue items
ALIASES = {"طوب احمر": "طوب طفلي", "بويه": "دهان", "حصي": "زلط", "سلاح": "حديد", "حديد تسليح": "حديد"}


def _covers(qset, tokset):
    from difflib import SequenceMatcher
    return all(w in tokset or (len(w) >= 5 and any(len(t) >= 5 and SequenceMatcher(None, w, t).ratio() >= 0.85 for t in tokset))
               for w in qset)


def _stem(w):
    """Very light plural stripping (دهانات -> دهان). Only for long words, so 'اسمنت' style words stay intact."""
    return w[:-2] if w.endswith("ات") and len(w) > 5 else w


def _terms(text):
    out = []
    for w in normalize(text).split():
        w = _stem(strip_al(w))
        if not w or w in STOP or (w in UNIT_SURFACE and w not in KEEP_UNIT_WORDS) or w.replace(".", "").isdigit():
            continue
        out.append(w)
    return out


def _grams(words):
    f = Counter()
    for w in words:
        f["w:" + w] += 2.0
        p = f"#{w}#"
        for i in range(len(p) - 2):
            f["c:" + p[i:i + 3]] += 0.5
    return f


@dataclass
class Item:
    category: str
    name: str
    units: dict = field(default_factory=dict)   # canonical unit -> list[Row]

    @property
    def rows(self):
        return [r for rs in self.units.values() for r in rs]


@dataclass
class Resolution:
    status: str                      # answer | clarify | abstain
    reason: str = ""
    item: Item | None = None
    unit: str | None = None
    options: list = field(default_factory=list)
    score: float = 0.0


class PriceRetriever:
    def __init__(self, csv_path):
        self.rows = pr.load([csv_path])
        # rows whose names differ only by a unit tag ("نحاس (طن)" / "نحاس (كيلو)") form one item with two units
        by, names = defaultdict(lambda: defaultdict(list)), {}
        for r in self.rows:
            key = (r.category, frozenset(_terms(r.item)))
            by[key][r.unit].append(r)
            names.setdefault(key, re.sub(r"\s*\(.*?\)", "", r.item).strip())
        self.items = [Item(k[0], names[k], dict(u)) for k, u in by.items()]
        self._tok = [set(_terms(i.category + " " + i.name)) for i in self.items]
        self._vec = [_grams(sorted(t)) for t in self._tok]
        df = Counter(k for v in self._vec for k in v)
        N = len(self._vec)
        self.idf = {k: math.log((1 + N) / (1 + d)) + 1 for k, d in df.items()}
        self._norm = [self._l2(v) for v in self._vec]

    def _l2(self, f):
        return math.sqrt(sum((v * self.idf.get(k, 1.0)) ** 2 for k, v in f.items())) or 1.0

    def score_all(self, query):
        q = normalize(query)
        for k, v in ALIASES.items():
            q = q.replace(k, v)
        qt = _terms(q)
        if not qt:
            return qt, []
        qv = _grams(qt)
        qn = self._l2(qv)
        out = []
        for i, dv in enumerate(self._vec):
            dot = sum(v * self.idf.get(k, 1.0) * dv[k] * self.idf.get(k, 1.0) for k, v in qv.items() if k in dv)
            out.append((dot / (qn * self._norm[i]), i))
        out.sort(reverse=True)
        return qt, out

    def resolve(self, query, unit=None):
        qt, scored = self.score_all(query)
        if not qt or not scored:
            return Resolution("abstain", "الصنف ده مش موجود في مرجع الأسعار المنشورة عندي")
        qset = set(qt)
        # every distinctive query word must appear (exactly or within one typo) in the candidate item or its
        # category; otherwise the query names something the catalogue does not hold ("بلاط ارضيات", "خشب موسكي")
        scored = [(s, i) for s, i in scored if _covers(qset, self._tok[i])]
        if not scored or scored[0][0] < MIN_SCORE:
            return Resolution("abstain", "الصنف ده مش موجود في مرجع الأسعار المنشورة عندي",
                              score=scored[0][0] if scored else 0.0)
        best = scored[0][0]
        close = [(s, i) for s, i in scored if s >= best * CLARIFY_RATIO]
        top = self.items[close[0][1]]
        top_tokens = self._tok[close[0][1]]
        item_only = set(_terms(top.name))
        # a query that contains every distinctive word of the top item is specific, even if siblings are close
        specific = item_only and item_only <= qset
        if specific:
            same_name = [(s, i) for s, i in close if self._tok[i] == top_tokens or set(_terms(self.items[i].name)) <= qset]
            exact = [i for _, i in same_name if set(_terms(self.items[i].name)) == qset]
            pick = exact[0] if exact else close[0][1]
            chosen = self.items[pick]
            # several rows that share a name across categories (e.g. "حديد عز" in two categories): merge by name
            return self._with_unit(chosen, unit, best)
        names = []
        for s, i in close:
            if self.items[i].name not in names:
                names.append(self.items[i].name)
        if len(names) > 1:
            return Resolution("clarify", "فيه أكتر من صنف قريب، تقصد أنهي واحد؟", options=names[:6], score=best)
        return self._with_unit(self.items[close[0][1]], unit, best)

    def _with_unit(self, item, unit, score):
        units = sorted(item.units)
        if unit == "متر؟":
            cand = [u for u in units if u in ("متر مكعب", "متر مربع", "متر طولي")]
            unit = cand[0] if len(cand) == 1 else None
            if unit is None and not cand:
                return Resolution("abstain", f"{item.name} متسعّر بوحدة {'، '.join(units)} مش بالمتر", item=item, score=score)
        if unit:
            if unit not in item.units:
                return Resolution("abstain", f"{item.name} متسعّر بوحدة {'، '.join(units)} بس، مش بـ{unit}", item=item, score=score)
            return Resolution("answer", item=item, unit=unit, score=score)
        if len(units) == 1:
            return Resolution("answer", item=item, unit=units[0], score=score)
        return Resolution("clarify", f"{item.name} متسعّر بأكتر من وحدة: {'، '.join(units)}. تقصد أنهي وحدة؟",
                          item=item, options=units, score=score)


def published_slices(item, unit):
    """Ranges over stated (non-estimate, non-stale) rows for one item and unit, one slice per (tax, tier).
    Rows with different tax treatment or price tier are never merged into one range."""
    groups = defaultdict(list)
    for r in item.units.get(unit, []):
        if r.precision in pr.NON_ALERT_PRECISION or r.stale:
            continue
        groups[(r.tax_flag, r.tier)].append(r)
    out = []
    for (tax, tier), rows in sorted(groups.items()):
        out.append({"tax": tax, "tier": tier, "low": min(r.low for r in rows), "high": max(r.high for r in rows),
                    "n": len(rows), "sources": sorted({r.source for r in rows}),
                    "dates": sorted({str(r.effective_date) for r in rows if r.effective_date})})
    return out
