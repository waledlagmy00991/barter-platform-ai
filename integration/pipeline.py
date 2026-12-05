# -*- coding: utf-8 -*-
"""
Integration pipeline: one code path from raw ad text to backend-ready JSON.

    from integration.pipeline import analyze_ad
    result = analyze_ad("عندي ٣٠ طن حديد في العاشر", asking_total_price=1_500_000)

Chains: NER model -> text normalization/parsing -> pricing model.
Optional: vision model verification when an image path is given.

The returned dict is the final JSON the backend consumes.
"""
import json
import os
import math
import re
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import spacy  # noqa: E402

# ------------------------------------------------------------------ models
_NER = None

CONDITION_KEYWORDS = {
    "هالك": "هالك", "سكراب": "هالك", "سكرابه": "هالك",
    "خردة": "هالك", "خرده": "هالك",
    "صدأ": "صدأ", "صدي": "صدأ", "مستعمل": "مستعمل",
    "استعمال": "مستعمل", "جديد": "جديد", "جداد": "جديد", "زيرو": "جديد",
    "شبه جديد": "مستعمل", "رجيع": "مستعمل", "مخزون": "مستعمل",
}

# alias substring -> canonical pricing material (longest match wins)
MATERIAL_ALIASES = {
    "حديد تسليح": "حديد تسليح", "حديد مسلح": "حديد تسليح",
    "حديد عز": "حديد تسليح", "حديد المصريين": "حديد تسليح",
    "حدبد": "حديد تسليح", "حديد": "حديد تسليح", "الحديد": "حديد تسليح",
    "حديد خردة": "حديد خردة", "خردة حديد": "حديد خردة",
    "حديد سكراب": "حديد خردة", "سكراب حديد": "حديد خردة",
    "خردة": "حديد خردة", "خرده": "حديد خردة",
    "صاج": "صاج", "الصاج": "صاج",
    "استانلس": "استانلس ستيل", "ستانلس": "استانلس ستيل",
    "خشب زان": "خشب زان", "خشب سويد": "خشب سويد", "خشب موسكي": "خشب موسكي",
    
     "خشب أبيض": "خشب سويد", "خشب ابيض": "خشب سويد",
    "خشب": "خشب سويد", "الخشب": "خشب سويد",
    "أبلكاش": "أبلكاش", "ابليكاش": "أبلكاش", "البلكاش": "أبلكاش",
    "ابلكاش": "أبلكاش",
    "MDF": "MDF", "mdf": "MDF", "ام دي اف": "MDF", "أم دي أف": "MDF",
    "بلاستيك": "بلاستيك مجروش", "بلاستك": "بلاستيك مجروش",
    "مجروش": "بلاستيك مجروش", "خرازة": "بلاستيك مجروش", "pet": "بلاستيك مجروش",
    "ألومنيوم": "ألومنيوم", "الومنيوم": "ألومنيوم", "ألمونيوم": "ألومنيوم",
    "المونيوم": "ألومنيوم", "المونيا": "ألومنيوم",
    "نحاس": "نحاس", "النحاس": "نحاس",
    "رصاص": "رصاص", "الرصاص": "رصاص",
    "أسمنت أبيض": "أسمنت أبيض", "اسمنت ابيض": "أسمنت أبيض",
    "أسمنت": "أسمنت", "اسمنت": "أسمنت",
    "جبس": "جبس", "الجبس": "جبس",
    "رمل": "رمل", "الرمل": "رمل", "رملة": "رمل",
    "زلط": "زلط", "الزلط": "زلط", "سن": "زلط",
    "طوب أبيض": "طوب أبيض", "طوب ابيض": "طوب أبيض",
    "طوب": "طوب أحمر", "الطوب": "طوب أحمر", "بلوكات": "طوب أحمر",
    "استالس": "استانلس ستيل", "إستانلس": "استانلس ستيل", "استنلس": "استانلس ستيل",
    "ستانليس": "استانلس ستيل", "ستيل": "استانلس ستيل",
    "برونز": "برونز", "البرونز": "برونز", "نحاس أصفر": "نحاس", "نحاس اصفر": "نحاس",
    "اكريليك": "اكريليك", "أكريليك": "اكريليك", "الاكريليك": "اكريليك",
    "كرتون": "كرتون", "الكرتون": "كرتون", "كرتونة": "كرتون",
    "سلوفان": "سلوفان", "السلوفان": "سلوفان",
    "زهر": "زهر", "الزهر": "زهر", "صفيح": "صاج", "الصفيح": "صاج",
    "فيبر": "فيبر", "الفيبر": "فيبر",
}
_GENERIC_DEFAULTS = {"خردة": "حديد خردة", "خرده": "حديد خردة", "pet": "بلاستيك مجروش", "خشب": "خشب سويد", "خشب أبيض": "خشب سويد",
                     "خشب ابيض": "خشب سويد", "طوب": "طوب أحمر",
                     "بلاستيك": "بلاستيك مجروش", "بلاستك": "بلاستيك مجروش",
                     "حديد": "حديد تسليح", "حدبد": "حديد تسليح"}

AR_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩٫", "0123456789.")
NUM_WORDS = {
    "واحد": 1, "واحدة": 1, "اتنين": 2, "اثنين": 2, "تلاتة": 3, "ثلاثة": 3,
    "أربعة": 4, "اربعة": 4, "أربع": 4, "خمسة": 5, "خمس": 5, "ستة": 6,
    "ست": 6, "سبعة": 7, "سبع": 7, "تمانية": 8, "ثمانية": 8, "تمنية": 8,
    "تسعة": 9, "تسع": 9, "عشرة": 10, "عشر": 10, "حداشر": 11,
    "اتناشر": 12, "اثناشر": 12, "تلاتاشر": 13, "أربعتاشر": 14,
    "اربعتاشر": 14, "خمستاشر": 15, "ستاشر": 16, "سبعتاشر": 17,
    "تمنتاشر": 18, "تسعتاشر": 19, "عشرين": 20, "تلاتين": 30,
    "ثلاثين": 30, "أربعين": 40, "اربعين": 40, "خمسين": 50, "ستين": 60,
    "سبعين": 70, "تمانين": 80, "ثمانين": 80, "تسعين": 90, "مية": 100,
    "مائة": 100, "مائتين": 200, "ميتين": 200, "تلتمية": 300,
    "ثلثمية": 300, "ربعمية": 400, "خمسمية": 500, "ستمية": 600,
    "سبعمية": 700, "تمنمية": 800, "ثمنمية": 800, "تسعمية": 900,
    "ألف": 1000, "الف": 1000, "ألفين": 2000, "الفين": 2000,
}
UNITS = ["طن", "كيلو جرام", "كيلوجرام", "كيلو", "كجم", "متر مكعب",
         "متر مربع", "متر طولي", "متر", "لوح", "ألواح", "الواح", "شيكارة", "شكارة",
         "شكاير", "شيكاير", "شيكاره", "شكاره", "ألف", "الف", "آلاف",
         "الاف", "لتر", "قطعة", "قطع", "حبة", "برميل", "عبوة"]
UNIT_CANON = {"كيلو جرام": "كيلو", "كيلوجرام": "كيلو", "كجم": "كيلو",
              "ألواح": "لوح", "الواح": "لوح", "شكارة": "شيكارة",
              "شكاير": "شيكارة", "شيكاير": "شيكارة", "شيكاره": "شيكارة",
              "شكاره": "شيكارة", "آلاف": "ألف",
              "الاف": "ألف", "الف": "ألف", "متر طولي": "متر"}


def _load_ner():
    global _NER
    if _NER is None:
        _NER = spacy.load(os.getenv("BARTER_NER_PATH", str(ROOT / "ner" / "model")))
    return _NER


def parse_quantity(text):
    """Parse a QUANTITY span like '٥٠ طن', 'خمسين كيلو', '٢٫٥ طن',
    'خمسة ونص متر مكعب', '١٥٠ ألف' -> (value, unit)."""
    t = text.strip().translate(AR_DIGITS)
    if re.search(r'[-−]\s*\d|\d[eE][+-]?\d|\d[,،٬]\d', t):
        return None, None
    t = t.replace("ونص", "ونص")
    unit = None
    for u in sorted(UNITS, key=len, reverse=True):
        if u in t:
            unit = UNIT_CANON.get(u, u)
            t = t.replace(u, " ")
            break
    half = 0.5 if "ونص" in t or "و نص" in t else 0.0
    t = t.replace("ونص", " ").replace("و نص", " ")
    m = re.search(r"\d+(?:\.\d+)?", t)
    if m:
        value = float(m.group(0))
    else:
        total = 0.0
        found = False
        for tok in t.split():
            if tok in NUM_WORDS:
                total += NUM_WORDS[tok]
                found = True
        if not found:
            return None, unit
        value = total
    value += half
    if not math.isfinite(value) or value <= 0:
        return None, unit
    return value, unit


def detect_condition(text):
    """Conservative keyword extraction, not independent condition verification.

    Overlapping phrases use the longest match. Negated or conflicting condition
    statements are unknown rather than silently treated as new or used.
    """
    occupied = set()
    conditions = set()
    negation = re.compile(r'(?:مش|موش|غير|ليس|بدون|خالي من|خالى من|مفيش|مافيش)\s*$')
    for kw in sorted(CONDITION_KEYWORDS, key=len, reverse=True):
        for match in re.finditer(re.escape(kw), text):
            span = set(range(match.start(), match.end()))
            if span & occupied:
                continue
            if negation.search(text[max(0, match.start()-16):match.start()]):
                return None
            occupied.update(span)
            conditions.add(CONDITION_KEYWORDS[kw])
    return next(iter(conditions)) if len(conditions) == 1 else None


def map_material(material_text):
    t = material_text.strip()
    if t in MATERIAL_ALIASES:
        return MATERIAL_ALIASES[t], t in _GENERIC_DEFAULTS
    for alias in sorted(MATERIAL_ALIASES, key=lambda a: (a in {'خردة','خرده','خشب','حديد','بلاستيك'}, -len(a))):
        if alias in t:
            return MATERIAL_ALIASES[alias], alias in _GENERIC_DEFAULTS
    return None, False


_CATEGORY = {"طوب أحمر": "طوب", "طوب أبيض": "طوب", "بلاستيك مجروش": None}
_COND = {"جديد": "new", "هالك": "scrap"}


def check_ask(material, condition, qty_value, qty_unit, total_price, material_confirmed=True):
    """Position of an asking total inside the published asking band.

    Uses pricing/src/price_engine.py. It never says fair or overpriced: the
    answer is below / within / above the published band, or cannot_say.
    """
    from pricing.src.pricing_api import handle_check
    if isinstance(qty_value, bool) or not math.isfinite(float(qty_value)) or float(qty_value) <= 0:
        raise ValueError("quantity must be finite and positive")
    out = {"position": "cannot_say", "reason": "", "asking_total_price_egp": total_price,
           "asking_unit_price_egp": None, "unit": qty_unit, "band": None,
           "basis": "published asking prices, not transaction prices"}
    if not material_confirmed:
        out["reason"] = "generic material word: confirm the material before any price position"
        return out
    if condition not in _COND:
        out["reason"] = "condition missing or unsupported: no price position"
        return out
    if not qty_unit:
        out["reason"] = "quantity unit missing: cannot convert the total to a unit price"
        return out
    category = _CATEGORY.get(material, material)
    if category is None:
        out["reason"] = "material has no published price slice"
        return out
    unit_price = float(total_price) / float(qty_value)
    out["asking_unit_price_egp"] = round(unit_price, 2)
    status, body = handle_check({"category": category, "unit": qty_unit,
                                 "price": unit_price, "condition": _COND[condition]})
    if status != 200:
        out["reason"] = body.get("error", "bad request")
        return out
    out["position"] = body["position"]
    out["reason"] = body.get("reason", "")
    out["band"] = body.get("band") if body["position"] != "cannot_say" else None
    return out


def analyze_ad(text, asking_total_price=None, image_path=None):
    """Full pipeline: text (+ optional price, + optional image) -> JSON."""
    if not isinstance(text, str) or not text.strip() or len(text) > 10000:
        raise ValueError('text must contain 1 to 10000 characters')
    if asking_total_price is not None:
        if isinstance(asking_total_price, bool) or not math.isfinite(float(asking_total_price)) or float(asking_total_price) <= 0:
            raise ValueError('asking_total_price must be finite and positive')
    nlp = _load_ner()
    doc = nlp(text)
    raw = {"MATERIAL": [], "QUANTITY": [], "LOCATION": []}
    for e in doc.ents:
        raw.setdefault(e.label_, []).append(e.text)

    material_raw = (raw.get("MATERIAL") or [None])[0]
    quantity_raw = (raw.get("QUANTITY") or [None])[0]
    location = (raw.get("LOCATION") or [None])[0]

    material, assumed_material = (None, False)
    if material_raw:
        material, assumed_material = map_material(material_raw)

    condition = detect_condition(text)

    # Scrap-context correction: an ad about scrap whose NER gave a generic
    # virgin material (حديد -> حديد تسليح) means the scrap form.
    if (material == "حديد تسليح" and condition in ("هالك", "صدأ")
            and any(k in text for k in ("خرد", "سكراب", "هالك"))):
        material = "حديد خردة"
        assumed_material = False

    qty_value, qty_unit = (None, None)
    if quantity_raw:
        qty_value, qty_unit = parse_quantity(quantity_raw)
        # User NER emits QUANTITY and UNIT separately. Attach only an adjacent
        # UNIT span, never a unit selected from an unrelated specification.
        if qty_unit is None:
            qspan = next((e for e in doc.ents if e.label_ == 'QUANTITY'), None)
            adjacent = [e for e in doc.ents if e.label_ == 'UNIT' and qspan is not None
                        and e.start_char >= qspan.end_char
                        and not text[qspan.end_char:e.start_char].strip()]
            if len(adjacent) == 1:
                qty_value, qty_unit = parse_quantity(quantity_raw + ' ' + adjacent[0].text)

    if qty_value is None:
        # The NER sometimes tags the UNIT but not the number in front of it
        # (ASCII digits before كيلو, for example). Take the number that sits
        # immediately before a UNIT span, digits or number word.
        words='|'.join(sorted(map(re.escape, NUM_WORDS), key=len, reverse=True))
        for ent in doc.ents:
            if ent.label_ != 'UNIT':
                continue
            before = text[:ent.start_char].rstrip()
            hit = re.search(r'(\d+(?:\.\d+)?|(?:' + words + r'))\s*$', before)
            if not hit:
                continue
            value, unit = parse_quantity(hit.group(1) + ' ' + ent.text)
            if value is not None and unit:
                qty_value, qty_unit = value, unit
                quantity_raw = quantity_raw or hit.group(1)
                break


    result = {
        "input_text": text,
        "entities": {
            "material_raw": material_raw,
            "material_canonical": material,
            "material_assumed_generic": bool(assumed_material),
            "quantity_raw": quantity_raw,
            "quantity_value": qty_value,
            "quantity_unit": qty_unit,
            "location": location,
            "condition_detected": condition,
        },
        "raw_entities": raw,
        "pricing": None,
        "verification": None,
        "warnings": [],
        "production_ready": False,
        "model_status": "development_only_independent_validation_incomplete",
    }

    if not material_raw:
        result["warnings"].append("لم يتم استخراج الخامة من النص")
    elif not material:
        result["warnings"].append(
            "الخامة المستخرجة غير معروفة: " + str(material_raw))
    if not quantity_raw:
        result["warnings"].append("لم يتم استخراج الكمية من النص")
    if not location:
        result["warnings"].append("لم يتم استخراج المكان من النص")

    if asking_total_price is not None:
        if material and qty_value:
            if condition is None:
                result["warnings"].append(
                    "حالة الخامة غير مذكورة؛ مش هنفترض إنها جديدة ومش هنصدر موقع سعر")
            result["pricing"] = check_ask(
                material, condition, qty_value, qty_unit, asking_total_price,
                material_confirmed=not assumed_material)
            if assumed_material:
                result["warnings"].append(
                    "الخامة عامة، تم الافتراض: " + material)
        else:
            result["warnings"].append(
                "لا يمكن التسعير بدون خامة وكمية واضحتين")

    if image_path:
        result["verification"] = verify_image(image_path, material)

    return result


def verify_image(image_path, expected_material=None):
    """Image check. Blocked while the vision execution status is not released; the current model is not wired in."""
    status_path = ROOT / 'vision/evaluation/execution_status.json'
    try:
        state = json.loads(status_path.read_text()).get('state')
    except (OSError, ValueError):
        state = None
    if state != 'INDEPENDENT_REVIEW_RELEASED':
        return {'available': False, 'operational': False,
                'status': 'blocked_integrity_review', 'detected_class': None,
                'confidence': None, 'match': None,
                'visual_condition_supported': False, 'production_validated': False,
                'note': 'التحقق بالصور متوقف لتدقيق سلامة البيانات. لا قبول أو رفض تلقائي، ولا كشف بصري معتمد للحالة.'}
    return {'available': False, 'operational': False, 'status': 'not_wired',
            'detected_class': None, 'confidence': None, 'match': None,
            'visual_condition_supported': False, 'production_validated': False,
            'note': 'نموذج الرؤية الحالي (vision/src/predict.py) دقته المقاسة مش كفاية للقرار التلقائي'}
