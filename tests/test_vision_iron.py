import numpy as np

from integration import vision_iron as vi


def test_disabled_by_default(monkeypatch):
    monkeypatch.delenv("VISION_IRON", raising=False)
    r = vi.hint("x.jpg")
    assert r["status"] == "disabled"
    assert r["production_validated"] is False


def test_never_names_a_form_or_condition(monkeypatch):
    monkeypatch.setenv("VISION_IRON", "1")
    r = vi.hint("x.jpg", embed_fn=lambda p: np.zeros((1, 768), dtype=np.float32))
    assert r["status"] in ("error", "uncertain", "hint_only_not_validated")
    assert "type" not in r and "rust" not in r
    for word in ("تسليح", "ماسورة", "صاج", "كمرة", "سلك", "صدأ"):
        assert word not in r["message_ar"]
