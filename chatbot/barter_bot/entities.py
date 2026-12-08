"""Rule-based slot extraction: quantity, unit, price, condition, city, phone, and a material-word lexicon.
Material *resolution* (which catalogue item) lives in retrieval.py; this module only finds the other slots
and masks entities so the intent classifier generalises to materials it has never seen."""
import re

from .textnorm import normalize, strip_al

# surface form (normalised) -> canonical unit used in the price corpus
UNIT_SURFACE = {
    "طن": "طن", "اطنان": "طن", "طنين": "طن",
    "كيلو": "كجم", "كجم": "كجم", "كيلوجرام": "كجم", "كيلوغرام": "كجم", "kg": "كجم",
    "متر مكعب": "متر مكعب", "م3": "متر مكعب", "م٣": "متر مكعب", "m3": "متر مكعب", "مكعب": "متر مكعب",
    "متر مربع": "متر مربع", "م2": "متر مربع", "m2": "متر مربع",
    "متر": "متر؟",  # bare metre: resolved from the item (cubic for sand/gravel, square for tiles)
    "طوبه": "طوبه", "طوب": "طوبه", "الف طوبه": "ألف طوبة", "الف": "ألف طوبة",
    "باليته": "البالتة", "باليت": "البالتة", "بالته": "البالتة", "بالتات": "البالتة", "بالتة": "البالتة",
    "عبوه": "العبوة", "جركن": "العبوة", "علبه": "العبوة", "برميل": "العبوة",
    "لوح": "لوح", "الواح": "لوح", "سبيكه": "سبيكة", "سبايك": "سبيكة", "لفه": "لفة", "لفات": "لفة",
}
_UNIT_RE = "|".join(sorted((re.escape(k) for k in UNIT_SURFACE), key=len, reverse=True))
_NUM = r"\d+(?:\.\d+)?"
QTY_RE = re.compile(rf"({_NUM})\s*({_UNIT_RE})(?![\w])")
PRICE_RE = re.compile(rf"({_NUM})\s*(?:جنيه|جنية|ج\b|egp|le\b|l\.e)")
PRICE_PREFIX_RE = re.compile(rf"(?:ب|بسعر|سعره|سعرها)\s*({_NUM})(?!\s*(?:{_UNIT_RE}))")
PHONE_RE = re.compile(r"(?<!\d)(?:\+?20)?0?(1[0125]\d{8})(?!\d)")

# Spoken numbers: "مية كيلو حديد" is 100 kilos, "40 ألف جنيه" is 40000 EGP.
_WORD_NUM = {
    "نص": 0.5, "ربع": 0.25,
    "واحد": 1, "واحده": 1, "اتنين": 2, "اثنين": 2, "تلاته": 3, "ثلاثه": 3,
    "اربعه": 4, "خمسه": 5, "سته": 6, "سبعه": 7, "تمانيه": 8, "تسعه": 9, "عشره": 10,
    "عشرين": 20, "تلاتين": 30, "اربعين": 40, "خمسين": 50, "ستين": 60,
    "سبعين": 70, "تمانين": 80, "تسعين": 90,
    "ميه": 100, "مئه": 100, "ميتين": 200, "مئتين": 200,
    "تلاتميه": 300, "ربعميه": 400, "خمسميه": 500, "ستميه": 600,
    "سبعميه": 700, "تمانميه": 800, "تسعميه": 900,
}
_MULT = {"الف": 1000, "الاف": 1000, "مليون": 1000000, "مليين": 2000000}
_WORD_NUM_RE = "|".join(sorted((re.escape(w) for w in _WORD_NUM), key=len, reverse=True))
_MULT_RE = "|".join(sorted((re.escape(w) for w in _MULT), key=len, reverse=True))
WORD_QTY_RE = re.compile(rf"({_WORD_NUM_RE})\s*({_UNIT_RE})(?![\w])")
WORD_PRICE_RE = re.compile(rf"({_WORD_NUM_RE})\s*(?:({_MULT_RE})\s*)?(?:جنيه|جنية)")
DIGIT_MULT_PRICE_RE = re.compile(rf"({_NUM})\s*({_MULT_RE})\s*(?:جنيه|جنية)")


def _word_value(word, mult=None):
    value = _WORD_NUM.get(word)
    if value is None:
        return None
    if mult:
        value *= _MULT[mult]
    return float(value)

CITIES = ["القاهره", "الجيزه", "الاسكندريه", "المنصوره", "الدقهليه", "طنطا", "الغربيه", "الشرقيه", "الزقازيق",
          "بورسعيد", "السويس", "الاسماعيليه", "دمياط", "كفر الشيخ", "المنوفيه", "شبين الكوم", "البحيره", "دمنهور",
          "الفيوم", "بني سويف", "المنيا", "اسيوط", "سوهاج", "قنا", "الاقصر", "اسوان", "العاشر من رمضان",
          "6 اكتوبر", "السادس من اكتوبر", "حلوان", "شبرا الخيمه", "القليوبيه", "بنها", "مطروح", "دمنهور",
          "العبور", "العاصمه الاداريه", "التجمع", "بدر", "السادات", "الغردقه", "شرم الشيخ", "جمصه", "ميت غمر"]
_CITY_NORM = sorted({normalize(c) for c in CITIES}, key=len, reverse=True)

# condition surface words
_NEW = {"جديد", "جديده", "جدد", "زيرو", "new"}
_USED = {"مستعمل", "مستعمله", "استعمال", "متستعمل", "used", "تاني", "كسر"}
_SCRAP = {"خرده", "سكراب", "scrap"}

# broader building-material vocabulary (general domain knowledge, includes items NOT in the price corpus),
# used for masking and for out-of-catalogue detection. Not tuned on the held-out sets.
EXTRA_MATERIAL_WORDS = {"رخام", "بلاط", "بلوك", "خرسانه", "جرانيت", "زجاج", "ماسوره", "مواسير", "صاج", "حصي",
                        "مسامير", "كابلات", "كابل", "بويه", "بوية", "دهان", "ارضيات", "باركيه", "زنك", "رصاص",
                        "قصدير", "برونز", "نحاس", "خردوات", "عزل", "جير", "جبسيه", "صرف", "سباكه", "كهرباء"}
STOPWORDS = {"سعر", "اسعار", "كام", "بكام", "تمن", "السوق", "النهارده", "دلوقتي", "عايز", "عاوز", "اعرف", "قولي",
             "ايه", "ال", "في", "من", "علي", "عن", "لو", "سمحت", "ممكن", "للبيع", "اشتري", "ابيع", "محتاج", "عندي",
             "المنشور", "المنشوره", "الحالي", "الطن", "طن", "جنيه", "هل", "ده", "دي", "ب", "يا", "باشا", "الاسبوع",
             "ورني", "دورلي", "فين", "الاقي", "حد", "بيبيع", "مين", "عنده", "ابدل", "اقايض", "مقابل", "بدل",
             "مقايضه", "اعلان", "جديد", "وعايز", "عايزه", "تسعيره", "بتاع", "بتاعه", "نوع", "صنف", "خامه", "ماده", "بالظبط", "قدر", "الف", "لل", "ل", "و"}


def build_material_lexicon(rows):
    """Tokens (article-stripped) that occur in catalogue categories/items plus the extra vocabulary."""
    lex = set(strip_al(w) for w in EXTRA_MATERIAL_WORDS)
    for r in rows:
        for w in normalize(r.category + " " + r.item).split():
            if len(w) > 1 and not w.isdigit():
                lex.add(strip_al(w))
    return lex - {strip_al(s) for s in STOPWORDS}


def mask_for_intent(text, lexicon):
    """Replace numbers, units and material words with placeholders (used by the classifier only)."""
    t = normalize(text)
    t = re.sub(rf"{_NUM}", " <n> ", t)
    out = []
    for w in t.split():
        if w == "<n>":
            out.append(w)
        elif w in UNIT_SURFACE:
            out.append("<u>")
        elif strip_al(w.lstrip("ب").lstrip("ل")) in lexicon or strip_al(w) in lexicon:
            out.append("<m>")
        else:
            out.append(w)
    return re.sub(r"(<m>\s*)+", "<m> ", " ".join(out)).strip()


def extract_quantity(text):
    t = normalize(text)
    m = QTY_RE.search(t)
    if m:
        return {"value": float(m.group(1)), "unit": UNIT_SURFACE[m.group(2)], "raw_unit": m.group(2)}
    m = WORD_QTY_RE.search(t)
    if m:
        value = _word_value(m.group(1))
        if value is not None:
            return {"value": value, "unit": UNIT_SURFACE[m.group(2)], "raw_unit": m.group(2)}
    return None


def extract_price(text):
    """Price in EGP. Needs a currency word or a 'ب<number>' pattern; a bare quantity is never read as price."""
    t = normalize(text)
    m = PRICE_RE.search(t)
    if m:
        return float(m.group(1))
    m = PRICE_PREFIX_RE.search(t)
    if m:
        return float(m.group(1))
    m = DIGIT_MULT_PRICE_RE.search(t)
    if m:
        return float(m.group(1)) * _MULT[m.group(2)]
    m = WORD_PRICE_RE.search(t)
    if m:
        return _word_value(m.group(1), m.group(2))
    return None


def extract_condition(text):
    ws = set(normalize(text).split())
    ws_nl = {strip_al(w) for w in ws}
    if ws & _SCRAP or ws_nl & _SCRAP:
        return "scrap"
    if ws & _USED or ws_nl & _USED:
        return "used"
    if ws & _NEW or ws_nl & _NEW:
        return "new"
    return None


# names that are also cement/gypsum brands: only a city when introduced by a preposition ("في السويس")
AMBIGUOUS_CITY = {normalize(c) for c in ("السويس", "حلوان", "بدر", "السادات", "الفيوم", "العبور", "سيناء")}


def extract_city(text, bare_ok=True):
    """Governorate/city named in the text. bare_ok=False (used while parsing free text that may also name a
    material) requires a preposition for brand-clashing names such as السويس or حلوان."""
    t = " " + normalize(text) + " "
    for c in _CITY_NORM:
        if f" في {c} " in t or f" ب{c} " in t:
            return c
        if f" {c} " in t and (bare_ok or c not in AMBIGUOUS_CITY):
            return c
    return None


def extract_phone(text):
    t = normalize(text).replace(" ", "").replace("-", "")
    m = PHONE_RE.search(t)
    return "0" + m.group(1) if m else None


def extract_unit(text):
    """A unit named without a number ("بكام للمتر", "بالطن"); leading ب/ل/لل/ال is stripped."""
    for w in normalize(text).split():
        for pre in ("", "ب", "ل", "لل", "بال", "لل", "ال"):
            if pre and not w.startswith(pre):
                continue
            base = w[len(pre):]
            if base in UNIT_SURFACE and base not in ("طوب", "الف"):
                return UNIT_SURFACE[base]
    return None
