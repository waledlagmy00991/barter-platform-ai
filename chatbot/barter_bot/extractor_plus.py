"""Deterministic layer 1 of the extractor: wider Egyptian place gazetteer with fuzzy matching (rapidfuzz),
bag/unit surface forms, spoken-number quantities ("خمسه وتلاتين طن", "13 ونص طن"), glued "5طن".
Falls back to the existing entities.py rules, so nothing that worked before is lost."""
import re

from .textnorm import normalize
from . import entities as E

try:
    from rapidfuzz import fuzz, process
except ImportError:  # keeps the bot running without the optional dependency
    fuzz = process = None

EXTRA_PLACES = """المحله الكبري;المحله;كفر الدوار;كفر الزيات;ميت غمر;شبين القناطر;شبين الكوم;برج العرب;برج العرب الجديده;
العباسيه;المرج;دار السلام;مدينه نصر;15 مايو;حلوان;التبين;الصف;اطفيح;ابو رواش;العمرانيه;امبابه;الهرم;فيصل;
المعادي;عين شمس;المطريه;السلام;الشروق;الرحاب;مدينتي;القاهره الجديده;مدينه السادات;بدر;العبور;الصالحيه الجديده;
ابو زعبل;قليوب;الخانكه;شبرا;شبرا الخيمه;بنها;طوخ;كفر شكر;ابو كبير;فاقوس;بلبيس;منيا القمح;العاشر من رمضان;
دسوق;بيلا;ادكو;رشيد;ابو حمص;كوم حماده;وادي النطرون;النوباريه;برج العرب;العامريه;المنتزه;سيدي جابر;العجمي;
بورفؤاد;بور فواد;بورسعيد;الاسماعيليه;فايد;القنطره;السويس;العين السخنه;الاداريه;العاصمه الاداريه;
طنطا;كفر الشيخ;دمنهور;ايتاي البارود;المنصوره;السنبلاوين;اجا;ميت سلسيل;زفتي;ابو تيج;ملوي;سمالوط;مغاغه;
بني مزار;الفيوم;بني سويف;الواسطي;سوهاج;جرجا;اخميم;نجع حمادي;ادفو;كوم امبو;ابو سمبل;الغردقه;سفاجا;
مرسي مطروح;العلمين;الداخله;الخارجه;العريش;رفح;شرم الشيخ;دهب;الطور""".replace("\n", "")
PLACES = sorted({normalize(p) for p in EXTRA_PLACES.split(";") if p.strip()} | set(E._CITY_NORM),
                key=len, reverse=True)

# extra unit surface forms found in listings (bags are the normal cement/gypsum unit)
UNITS_PLUS = {"شيكاره": "شيكارة", "شيكاير": "شيكارة", "شكاره": "شيكارة", "شكاير": "شيكارة", "شيكارات": "شيكارة",
              "متر طولي": "متر طولي", "قطعه": "قطعة", "قطع": "قطعة", "عبوات": "العبوة"}
_UNITS_ALL = {**E.UNIT_SURFACE, **UNITS_PLUS}
_UNIT_RE = "|".join(sorted((re.escape(k) for k in _UNITS_ALL), key=len, reverse=True))

_ONES = {"واحد": 1, "اتنين": 2, "اثنين": 2, "تلاته": 3, "ثلاثه": 3, "اربعه": 4, "خمسه": 5, "سته": 6, "سبعه": 7,
         "تمانيه": 8, "ثمانيه": 8, "تسعه": 9, "عشره": 10, "حداشر": 11, "اتناشر": 12, "تلتاشر": 13, "اربعتاشر": 14,
         "خمستاشر": 15, "ستاشر": 16, "سبعتاشر": 17, "تمنتاشر": 18, "تسعتاشر": 19}
_TENS = {"عشرين": 20, "تلاتين": 30, "ثلاثين": 30, "اربعين": 40, "خمسين": 50, "ستين": 60, "سبعين": 70,
         "تمانين": 80, "ثمانين": 80, "تسعين": 90}
_HUND = {"ميه": 100, "مايه": 100, "ميتين": 200, "تلتميه": 300, "ربعميه": 400, "خمسميه": 500, "ستميه": 600,
         "سبعميه": 700, "تمنميه": 800, "تسعميه": 900}
_THOU = {"الف": 1000, "الفين": 2000}
_WORDS = {**_ONES, **_TENS, **_HUND, **_THOU}


def _words_value(tokens):
    """Value of a run of spoken-number tokens, or None. 'و' joins parts, 'ونص' adds .5."""
    total, seen, half = 0, False, False
    for t in tokens:
        if t in ("و", ""):
            continue
        if t.startswith("و") and t[1:] in _WORDS:
            t = t[1:]
        if t in ("ونص", "ونصف", "نص", "نصف"):
            half = True
            continue
        if t not in _WORDS:
            return None
        total += _WORDS[t]
        seen = True
    return (total + (0.5 if half else 0)) if seen else None


def extract_quantity(text):
    t = normalize(text)
    t = re.sub(r"(\d)\s*ونص", r"\1.5", t)  # "13 ونص طن" -> 13.5 طن
    m = re.search(rf"(\d+(?:\.\d+)?)\s*({_UNIT_RE})(?![\w])", t)
    if m:
        return {"value": float(m.group(1)), "unit": _UNITS_ALL[m.group(2)], "raw_unit": m.group(2)}
    toks = t.split()
    for i, w in enumerate(toks):
        if w in _UNITS_ALL or (i + 1 < len(toks) and f"{w} {toks[i+1]}" in _UNITS_ALL):
            unit = w if w in _UNITS_ALL else f"{w} {toks[i+1]}"
            j = i
            while j > 0 and i - j < 4 and (toks[j - 1] in _WORDS or toks[j - 1] in ("و", "ونص", "ونصف")
                                          or (toks[j - 1].startswith("و") and toks[j - 1][1:] in _WORDS)):
                j -= 1
            v = _words_value(toks[j:i]) if j < i else None
            if v is not None:
                return {"value": v, "unit": _UNITS_ALL[unit], "raw_unit": unit}
    return E.extract_quantity(text)


def extract_city(text, bare_ok=True, cutoff=88):
    """Exact gazetteer hit first (longest name wins), then fuzzy n-gram match for typos ("المنصوره"/"المنصورة")."""
    hit = E.extract_city(text, bare_ok)
    t = " " + normalize(text) + " "
    best = None
    for c in PLACES:  # longest first, so 'برج العرب الجديده' beats 'برج العرب'
        if f" {c} " in t or f" في {c} " in t or f" ب{c} " in t:
            if c not in E.AMBIGUOUS_CITY or bare_ok or f" في {c} " in t:
                best = c
                break
    if best:
        return best if not hit or len(best) >= len(hit) else hit
    if hit:
        return hit
    if process is None:
        return None
    words = normalize(text).split()
    for n in (3, 2, 1):
        for i in range(len(words) - n + 1):
            g = " ".join(words[i:i + n]).lstrip("ب") if n == 1 else " ".join(words[i:i + n])
            if len(g) < 5 or g.isdigit() or g in E.AMBIGUOUS_CITY:
                continue
            r = process.extractOne(g, PLACES, scorer=fuzz.ratio, score_cutoff=cutoff)
            if r:
                return r[0]
    return None


extract_price = E.extract_price
extract_phone = E.extract_phone
extract_condition = E.extract_condition
