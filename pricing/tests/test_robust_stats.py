import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from robust_stats import decay_weights, is_far_above, robust_level, weighted_median  # noqa: E402


def test_weighted_median_plain_when_weights_equal():
    assert weighted_median([1, 2, 100], [1, 1, 1]) == 2


def test_single_date_equals_plain_median():
    lv = robust_level([100, 110, 120, 130, 900], ["2026-11-25"] * 5, "2026-11-25")
    assert lv["median"] == 120 and lv["n_dates"] == 1


def test_recent_rows_weigh_more():
    lv = robust_level([100, 100, 200, 200, 200], ["2026-11-01"] * 2 + ["2026-11-25"] * 3, "2026-11-25")
    assert lv["median"] == 200
    assert decay_weights(["2026-11-24"], "2026-11-25")[0] == 0.85


def test_far_above_needs_history():
    one_day = robust_level([100, 101, 102, 103, 104], ["2026-11-25"] * 5, "2026-11-25")
    assert not is_far_above(500, one_day, 0.12)
    multi = robust_level([100, 101, 102, 103, 104], ["2026-11-24"] * 2 + ["2026-11-25"] * 3, "2026-11-25")
    assert is_far_above(500, multi, 0.12)
    assert not is_far_above(105, multi, 0.12)
