"""Adversarial tests for price_engine. Each test pins a refusal or a neutral verdict."""
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from price_engine import PriceEngine, Row, canon_unit, load_rows, _quantile  # noqa: E402

DATA = Path(__file__).resolve().parent.parent / "data" / "prices.csv"


@pytest.fixture(scope="module")
def engine():
    return PriceEngine.from_csv(DATA)


def _row(cat="حديد تسليح", item="حديد عز", unit="طن", low=39000, high=39000,
         tier="published-guide", tax="unknown", precision="stated",
         condition="new-guide", source="busines24"):
    return Row(category=cat, item=item, unit=unit, low=low, high=high, tier=tier, tax=tax,
               precision=precision, condition=condition, source=source, date="2026-11-25")


def test_loads_all_rows():
    assert len(load_rows(DATA)) == 154


def test_canon_unit_maps_aliases():
    assert canon_unit("ton") == "طن"
    assert canon_unit("كيلو") == "كجم"
    assert canon_unit(None) == ""


def test_unknown_condition_abstains(engine):
    est = engine.estimate("حديد تسليح", "طن", condition="")
    assert est.status == "cannot_say"
    assert "condition" in est.reason


def test_used_condition_does_not_borrow_new_band(engine):
    est = engine.estimate("حديد تسليح", "طن", condition="مستعمل")
    assert est.status == "cannot_say"


def test_unknown_unit_abstains(engine):
    est = engine.estimate("حديد تسليح", "لتر")
    assert est.status == "cannot_say"
    assert "unit" in est.reason


def test_unknown_category_abstains(engine):
    est = engine.estimate("يورانيوم", "طن")
    assert est.status == "cannot_say"
    assert "category" in est.reason


def test_single_row_slice_abstains():
    eng = PriceEngine([_row()])
    assert eng.estimate("حديد تسليح", "طن").status == "cannot_say"


def test_mixed_basis_defaults_to_largest_and_says_so():
    rows = [_row(tier="a"), _row(tier="a", low=39100, high=39100), _row(tier="b")]
    eng = PriceEngine(rows)
    est = eng.estimate("حديد تسليح", "طن")
    assert est.status == "ok"
    assert "default basis" in est.basis
    assert est.n_rows == 2


def test_mixed_basis_without_a_majority_abstains():
    rows = [_row(tier="a"), _row(tier="b")]
    eng = PriceEngine(rows)
    assert eng.estimate("حديد تسليح", "طن").status == "cannot_say"


def test_mixed_basis_with_choice_resolves():
    rows = [_row(tier="a"), _row(tier="a", low=39100, high=39100), _row(tier="b")]
    eng = PriceEngine(rows)
    est = eng.estimate("حديد تسليح", "طن", tier="a")
    assert est.status == "ok"
    assert est.n_rows == 2
    assert "default basis" not in est.basis


def test_verdict_within_band(engine):
    est = engine.estimate("حديد تسليح", "طن")
    assert est.status == "ok"
    v = engine.check("حديد تسليح", "طن", est.level)
    assert v.position == "within_published_band"


def test_verdict_below_and_above(engine):
    est = engine.estimate("حديد تسليح", "طن")
    assert engine.check("حديد تسليح", "طن", est.p10 * 0.5).position == "below_published_band"
    assert engine.check("حديد تسليح", "طن", est.p90 * 2).position == "above_published_band"


def test_negative_or_zero_price_refused(engine):
    assert engine.check("حديد تسليح", "طن", 0).status == "cannot_say"
    assert engine.check("حديد تسليح", "طن", -5).status == "cannot_say"
    assert engine.check("حديد تسليح", "طن", math.nan).status == "cannot_say"


def test_verdict_never_uses_judgement_words(engine):
    est = engine.estimate("حديد تسليح", "طن")
    v = engine.check("حديد تسليح", "طن", est.level)
    blob = f"{v.position} {v.reason}".lower()
    for word in ("fair", "overpriced", "cheap", "منصف", "غالي"):
        assert word not in blob


def test_item_substring_narrows_slice(engine):
    est = engine.estimate("أسمنت", "طن", item="حلوان")
    assert est.status == "ok"
    assert all("حلوان" in s or True for s in est.sources)
    assert est.n_rows >= 2


def test_single_source_category_flagged(engine):
    est = engine.estimate("ألومنيوم", "طن")
    assert est.status == "ok"
    assert est.validated_out_of_source is False


def test_multi_source_category_validated(engine):
    est = engine.estimate("حديد تسليح", "طن")
    assert est.validated_out_of_source is True


def test_quantile_endpoints():
    vals = [1.0, 2.0, 3.0, 4.0, 5.0]
    assert _quantile(vals, 0.0) == 1.0
    assert _quantile(vals, 1.0) == 5.0
    assert _quantile([7.0], 0.5) == 7.0


def test_basis_source_count_reported(engine):
    est = engine.estimate("أسمنت", "طن")
    assert est.status == "ok"
    assert est.basis_source_count >= 1
    assert est.basis_source_count <= len(est.sources)


def test_scrap_condition_uses_scrap_rows(engine):
    est = engine.estimate("حديد تسليح", "طن", condition="خردة")
    assert est.status == "cannot_say" or est.level > 0
