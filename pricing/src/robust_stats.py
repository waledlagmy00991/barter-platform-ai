"""Time-decayed weighted median and MAD for asking-price slices (weight = 0.85 ** age_in_days).
With one observation date the decay changes nothing, so results equal the plain median; it only starts
to matter once the daily snapshot file has several dates."""
from __future__ import annotations

from datetime import date as _date

DECAY = 0.85


def weighted_median(values: list[float], weights: list[float]) -> float:
    pairs = sorted(zip(values, weights))
    total = sum(w for _, w in pairs)
    acc = 0.0
    for v, w in pairs:
        acc += w
        if acc >= total / 2.0:
            return v
    return pairs[-1][0]


def decay_weights(dates: list[str], ref_date: str, decay: float = DECAY) -> list[float]:
    ref = _date.fromisoformat(ref_date)
    out = []
    for d in dates:
        age = max((ref - _date.fromisoformat(d)).days, 0)
        out.append(decay ** age)
    return out


def robust_level(prices: list[float], dates: list[str], ref_date: str) -> dict:
    """Weighted median, scaled MAD (1.4826 * weighted median of |p - median|), n and distinct dates."""
    w = decay_weights(dates, ref_date)
    med = weighted_median(prices, w)
    mad = 1.4826 * weighted_median([abs(p - med) for p in prices], w)
    return {"median": med, "mad": mad, "n": len(prices), "n_dates": len(set(dates))}


def is_far_above(price: float, level: dict, rel: float, mad_k: float = 2.5) -> bool:
    """True only when price is above both the relative cap and median + k*MAD. Needs >= 2 dates and 5 rows."""
    if level["n"] < 5 or level["n_dates"] < 2:
        return False
    return price > max(level["median"] * (1 + rel), level["median"] + mad_k * level["mad"])
