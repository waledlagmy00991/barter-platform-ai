"""Private, non-validated photo hint for the owner-only bot.

Off unless the environment variable VISION_HINT=1. Never imported by integration.pipeline or telegram_demo,
so verify_image stays blocked and the photo model stays a hint, never a verdict (docs/MODELS.md).

  from integration.vision_hint import hint
  hint(image_path: str) -> dict

Rules (fixed by the owner): answer only at or above the 0.60 gate; never name plain structural steel or rebar;
aluminum is only ever "possible_aluminum"; every result carries a plain sentence that the model was trained
on a small photo set; production_validated is always False.
"""
import os
import pickle
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HEAD_PATH = ROOT / "vision" / "artifacts" / "m11_head.pkl"
GATE = 0.60
STEEL_CLASSES = {"plain_structural_steel", "rebar_steel"}
AR = {
    "wood_mdf_plywood": "خشب (خشب أو MDF أو أبلكاش، مش هقدر أفرق بينهم من الصورة)",
    "bricks": "طوب", "copper": "نحاس أحمر", "brass": "نحاس أصفر",
    "plastics_pvc": "بلاستيك", "rusty_iron_scrap": "حديد صدأ أو خردة",
    "aluminum": "ألومنيوم",
}
TRAINING_NOTE = "التخمين ده جاي من موديل اتدرّب على مجموعة صور صغيرة، فاعتبره تلميح مش تأكيد."
NOT_SURE = "مش قادر أحدد الخامة من الصورة دي."

_cache = {}


def _enabled():
    return os.environ.get("VISION_HINT") == "1"


def _result(status, material=None, confidence=None, text=NOT_SURE, top3=None):
    return {"status": status, "material": material, "confidence": confidence,
            "message_ar": f"{text} {TRAINING_NOTE}".strip(), "top3": top3 or [],
            "production_validated": False, "validated": False}


def _load_head(path=None):
    path = str(path or HEAD_PATH)
    if path not in _cache:
        with open(path, "rb") as fh:
            _cache[path] = pickle.load(fh)
    return _cache[path]


def _embed(image_path, backbone):
    import numpy as np
    import torch
    from PIL import Image
    from transformers import AutoImageProcessor, AutoModel
    if backbone not in _cache:
        _cache[backbone] = (AutoImageProcessor.from_pretrained(backbone), AutoModel.from_pretrained(backbone).eval())
    proc, model = _cache[backbone]
    with torch.no_grad():
        hidden = model(**proc(images=[Image.open(image_path).convert("RGB")], return_tensors="pt")).last_hidden_state
        vec = torch.cat([hidden[:, 0], hidden[:, 1:].mean(1)], 1)
        return torch.nn.functional.normalize(vec, dim=1).numpy()


def hint(image_path, head=None, embed_fn=None):
    """Return a hint dict. Statuses: disabled, error, uncertain, cannot_name_steel_from_photo,
    possible_aluminum, hint_only_not_validated."""
    if not _enabled():
        return _result("disabled", text="تلميح الصور مقفول.")
    try:
        head = head or _load_head()
        vec = (embed_fn or (lambda p: _embed(p, head["backbone"])))(image_path)
        import numpy as np
        full = np.zeros(len(head["classes"]))
        full[head["clf"].classes_] = head["clf"].predict_proba(vec)[0]
    except Exception:
        return _result("error", text="معرفتش أقرأ الصورة دي.")
    order = full.argsort()[::-1]
    best, cls = float(full[order[0]]), head["classes"][order[0]]
    top3 = [{"material": head["classes"][i], "p": round(float(full[i]), 4)}
            for i in order[:3] if head["classes"][i] not in STEEL_CLASSES]
    conf = round(best, 4)
    if best < head.get("gate", GATE) and best < GATE:
        return _result("uncertain", confidence=conf)
    if cls in STEEL_CLASSES:
        return _result("cannot_name_steel_from_photo", confidence=conf,
                       text="مش هقدر أحدد نوع الحديد من الصورة.")
    if cls == "aluminum":
        return _result("possible_aluminum", material="aluminum", confidence=conf, top3=top3,
                       text="ممكن يكون ألومنيوم، بس ده تلميح بس.")
    return _result("hint_only_not_validated", material=cls, confidence=conf, top3=top3,
                   text=f"الصورة أقرب لـ {AR.get(cls, cls)}.")
