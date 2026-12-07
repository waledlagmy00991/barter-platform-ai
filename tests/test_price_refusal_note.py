from telegram_demo.price_ref import refusal_note


def test_reasons_map_to_plain_arabic():
    cases = {
        "material_assumed": "تأكيد الخامة",
        "unit 'كيلو' is not covered": "تقدير للوحدة",
        "condition must be explicit (new/scrap)": "كفاية للحالة",
        "slice splits across bases, none with 2+ rows; choose one": "مختلطة الأساس",
        "only 1 published row(s) for this slice; need 2": "قليلة أوي",
        "category 'خشب' is not covered": "مفيش أسعار منشورة",
        "": "محتاج بيانات",
    }
    for reason, expected in cases.items():
        assert expected in refusal_note(reason), (reason, refusal_note(reason))


def test_a_thin_slice_is_not_described_as_mixed_basis():
    assert "مختلطة" not in refusal_note("only 3 published row(s) for this slice; need 2")
