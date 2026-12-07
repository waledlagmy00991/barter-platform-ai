"""Iron-only photo hint (demo). Off unless VISION_IRON=1.

One logistic head on the frozen DINOv2-small int8 encoder the service already ships:
iron vs not-iron. Data, protocol and every number live in
vision/data/iron_gate_manifest.json, and vision/train_iron_gate.py reproduces them.

Measured there, 267 labelled photos, source-grouped 5-fold out-of-fold, gate 0.6:
iron recall 0.733, false-iron rate 0.031. Held out by source it does not transfer:
training on Commons and testing on the Egyptian supplier photos gives iron recall
0.292, the reverse gives 0.235. So this stays off.

Rules: answer only at or above the gate, otherwise abstain; never name a form
(rebar, pipe, sheet, beam, wire), a rust level or any other condition; never give a
reuse or safety verdict; say plainly that the model saw a small photo set.
production_validated is always False.

  from integration.vision_iron import hint
  hint(image_path, embed_fn=...) -> dict
"""
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
ART = ROOT / "vision" / "artifacts"
NOTE = "التخمين ده جاي من موديل اتدرّب على مجموعة صور صغيرة، فاعتبره تلميح مش تأكيد."

_cache = {}


def _enabled():
    return os.environ.get("VISION_IRON") == "1"


def _head():
    if "h" not in _cache:
        z = np.load(ART / "4-iron_gate.npz", allow_pickle=True)
        _cache["h"] = {"coef": z["coef"], "intercept": z["intercept"],
                       "classes": [str(c) for c in z["classes"]], "gate": float(z["gate"])}
    return _cache["h"]


def _result(status, **kw):
    out = {"status": status, "material": None, "condition": None,
           "production_validated": False, "validated": False}
    out.update(kw)
    return out


def hint(image_path, embed_fn=None):
    if not _enabled():
        return _result("disabled", message_ar="تلميح الصور مقفول.")
    try:
        h = _head()
        vec = embed_fn(image_path)
        logits = vec @ h["coef"].T + h["intercept"]
        if logits.shape[1] == 1:  # binary head: one logit, classes[1] is iron
            p_iron = float(1.0 / (1.0 + np.exp(-logits[0, 0])))
        else:
            e = np.exp(logits - logits.max(1, keepdims=True))
            p_iron = float((e / e.sum(1, keepdims=True))[0][h["classes"].index("iron")])
    except Exception:  # noqa: BLE001 - never crash the bot on a bad photo
        return _result("error", message_ar="معرفتش أقرأ الصورة دي.")
    if p_iron < h["gate"]:
        return _result("uncertain", iron_confidence=round(p_iron, 3),
                       message_ar=("الصورة دي مش واضح إنها حديد. مش هأكد خامة من صورة زي دي، "
                                   "محتاج صورة أقرب أو تجربة مغناطيس. " + NOTE))
    return _result("hint_only_not_validated", material="iron",
                   iron_confidence=round(p_iron, 3),
                   message_ar=" ".join(["الصورة شكلها حديد، وده تلميح مش تأكيد.",
                                        "مش هأسمّي شكل الحديد ولا حالته من الصورة دي.", NOTE]))
