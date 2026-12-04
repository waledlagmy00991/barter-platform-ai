import numpy as np
import pytest

from integration import vision_hint as vh

CLASSES = ["aluminum", "bricks", "plain_structural_steel", "rebar_steel", "wood_mdf_plywood"]


class FakeClf:
    classes_ = np.arange(len(CLASSES))

    def __init__(self, probs):
        self.probs = np.array([probs])

    def predict_proba(self, vec):
        return self.probs


def run(probs, monkeypatch, flag="1"):
    if flag is None:
        monkeypatch.delenv("VISION_HINT", raising=False)
    else:
        monkeypatch.setenv("VISION_HINT", flag)
    head = {"clf": FakeClf(probs), "classes": CLASSES, "gate": 0.6, "backbone": "x"}
    return vh.hint("p.jpg", head=head, embed_fn=lambda p: np.zeros((1, 4)))


def test_disabled_without_flag(monkeypatch):
    r = run([0, 1, 0, 0, 0], monkeypatch, flag=None)
    assert r["status"] == "disabled" and r["material"] is None


def test_flag_must_be_exactly_one(monkeypatch):
    assert run([0, 1, 0, 0, 0], monkeypatch, flag="true")["status"] == "disabled"


def test_answers_above_gate_and_is_never_validated(monkeypatch):
    r = run([0.05, 0.05, 0.05, 0.05, 0.8], monkeypatch)
    assert r["status"] == "hint_only_not_validated" and r["material"] == "wood_mdf_plywood"
    assert r["production_validated"] is False and r["validated"] is False
    assert vh.TRAINING_NOTE in r["message_ar"]


def test_below_gate_says_cannot_tell(monkeypatch):
    r = run([0.2, 0.2, 0.2, 0.2, 0.2], monkeypatch)
    assert r["status"] == "uncertain" and r["material"] is None and vh.NOT_SURE in r["message_ar"]


@pytest.mark.parametrize("probs", [[0, 0, 0.9, 0.1, 0], [0, 0, 0.1, 0.9, 0]])
def test_never_names_steel_or_rebar(probs, monkeypatch):
    r = run(probs, monkeypatch)
    assert r["status"] == "cannot_name_steel_from_photo" and r["material"] is None
    assert all(t["material"] not in vh.STEEL_CLASSES for t in r["top3"])
    assert "steel" not in str(r).replace("cannot_name_steel_from_photo", "")


def test_aluminum_is_only_a_hint(monkeypatch):
    r = run([0.9, 0.05, 0.02, 0.02, 0.01], monkeypatch)
    assert r["status"] == "possible_aluminum" and "تلميح" in r["message_ar"]


def test_error_never_raises(monkeypatch):
    monkeypatch.setenv("VISION_HINT", "1")
    r = vh.hint("p.jpg", head={"clf": FakeClf([1, 0, 0, 0, 0]), "classes": CLASSES, "backbone": "x"},
                embed_fn=lambda p: (_ for _ in ()).throw(OSError("bad")))
    assert r["status"] == "error" and r["material"] is None


def test_pipeline_and_bot_do_not_import_it():
    from pathlib import Path
    root = Path(vh.ROOT)
    for f in list((root / "integration").glob("*.py")) + list((root / "telegram_demo").glob("*.py")):
        if f.name != "vision_hint.py":
            assert "vision_hint" not in f.read_text(encoding="utf-8")
