"""Iron-only photo hint (demo). Off unless VISION_IRON=1.

Runs on the frozen DINOv2-small int8 encoder the service already ships, with three
small logistic heads trained on hand-labelled Commons/Openverse photos:

  gate  : iron vs not-iron          (grouped CV 0.957, n=276, 190 uploader groups)
  type  : rebar/pipe/sheet/beam/wire/scrap/object (grouped CV 0.755, n=212, 151 groups)
  rust  : none/light/medium/heavy   (grouped CV 0.529, n=221, 159 groups)

Rules: answer only at or above the head's gate, otherwise abstain; never give a
rust percentage; never give a reuse or safety verdict; say plainly that the model
saw a small photo set. production_validated is always False.

  from integration.vision_iron import hint
  hint(image_path, embed_fn=...) -> dict
"""
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
ART = ROOT / "vision" / "artifacts"
NOTE = "التخمين ده جاي من موديل اتدرّب على مجموعة صور صغيرة، فاعتبره تلميح مش تأكيد."
TYPE_AR = {"rebar": "سيخ حديد تسليح", "pipe": "ماسورة حديد", "sheet": "ألواح صاج",
           "beam": "كمرة أو زاوية", "wire": "سلك حديد", "scrap": "خردة حديد مخلوطة",
           "object": "قطعة حديد مش من أشكال البناء المعروفة"}
RUST_AR = {"none": "مفيش صدأ باين", "light": "صدأ خفيف", "medium": "صدأ متوسط", "heavy": "صدأ كتير"}

_cache = {}


def _enabled():
    return os.environ.get("VISION_IRON") == "1"


def _heads():
    if "h" not in _cache:
        h = {}
        for name in ("gate", "type", "rust"):
            z = np.load(ART / f"3-iron_{name}.npz", allow_pickle=True)
            h[name] = {"coef": z["coef"], "intercept": z["intercept"],
                       "classes": [str(c) for c in z["classes"]], "gate": float(z["gate"])}
        _cache["h"] = h
    return _cache["h"]


def _proba(h, vec):
    z = vec @ h["coef"].T + h["intercept"]
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return (e / e.sum(1, keepdims=True))[0]


def _result(status, **kw):
    out = {"status": status, "material": None, "type": None, "rust": None,
           "condition": None, "production_validated": False, "validated": False,
           "top3_type": [], "top3_rust": []}
    out.update(kw)
    return out


def hint(image_path, embed_fn=None):
    if not _enabled():
        return _result("disabled", message_ar="تلميح الصور مقفول.")
    try:
        heads = _heads()
        vec = embed_fn(image_path)
    except Exception:  # noqa: BLE001 - never crash the bot on a bad photo
        return _result("error", message_ar="معرفتش أقرأ الصورة دي.")
    try:
        gp = _proba(heads["gate"], vec)
        p_iron = float(gp[heads["gate"]["classes"].index("iron")])
        if p_iron < heads["gate"]["gate"]:
            return _result("uncertain", iron_confidence=round(p_iron, 3),
                           message_ar=("الصورة دي مش واضح إنها حديد. مش هأكد خامة من صورة زي دي، "
                                       "محتاج صورة أقرب أو تجربة مغناطيس. " + NOTE))
        tp = _proba(heads["type"], vec)
        rp = _proba(heads["rust"], vec)
    except Exception:  # noqa: BLE001
        return _result("error", message_ar="معرفتش أقرأ الصورة دي.")
    ti, ri = int(tp.argmax()), int(rp.argmax())
    out = _result("hint_only_not_validated", material="iron",
                  iron_confidence=round(p_iron, 3),
                  top3_type=[{"type": heads["type"]["classes"][i], "p": round(float(tp[i]), 3)}
                             for i in np.argsort(-tp)[:3]],
                  top3_rust=[{"rust": heads["rust"]["classes"][i], "p": round(float(rp[i]), 3)}
                             for i in np.argsort(-rp)[:3]])
    parts = ["الصورة شكلها حديد."]
    if tp[ti] >= heads["type"]["gate"]:
        out["type"] = heads["type"]["classes"][ti]
        out["type_confidence"] = round(float(tp[ti]), 3)
        parts.append(f"أقرب شكل: {TYPE_AR.get(out['type'], out['type'])}.")
    else:
        parts.append("مش قادر أحدد شكل الحديد من الصورة دي، محتاج صورة أقرب.")
    if rp[ri] >= heads["rust"]["gate"] and heads["rust"]["classes"][ri] in ("none", "heavy"):
        out["rust"] = heads["rust"]["classes"][ri]
        out["rust_confidence"] = round(float(rp[ri]), 3)
        parts.append(f"حالة السطح: {RUST_AR[out['rust']]}.")
    elif rp[ri] >= heads["rust"]["gate"]:
        parts.append("باين على السطح صدأ، بس مش هأقدر أحدد مستواه من الصورة دي.")
    else:
        parts.append("مستوى الصدأ مش واضح من الصورة دي.")
    if out["type"] is None and out["rust"] is None:
        out["status"] = "uncertain"
    parts.append(NOTE)
    out["message_ar"] = " ".join(parts)
    return out
