from pathlib import Path

from telegram_demo.price_ref import estimate_reference, format_as_of


def test_band_carries_the_date_it_was_published():
    p = estimate_reference("حديد تسليح", "جديد", "القاهرة", 30, "طن")
    assert p["supported"] is True
    assert p["as_of"] == "2026-11-25"
    assert p["band"]["as_of"] == "2026-11-25"
    assert format_as_of(p["as_of"]) == "25 نوفمبر 2026"


def test_missing_or_bad_date_renders_empty():
    assert format_as_of(None) == ""
    assert format_as_of("") == ""
    assert format_as_of("not-a-date") == ""


def test_refused_estimate_has_no_date():
    p = estimate_reference("حديد تسليح", "مستعمل", "القاهرة", 30, "طن")
    assert p["supported"] is False
    assert p["as_of"] is None


def test_card_prints_the_reference_date():
    src = (Path(__file__).resolve().parent.parent / "telegram_demo" / "proposals.py").read_text(encoding="utf-8")
    assert "الأسعار منشورة في" in src
