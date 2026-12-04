"""Arabic text normalisation shared by the classifier, entity extractor and retriever."""
import re

_TASHKEEL = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u0640]")
_AR_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩٫٬", "0123456789.,")
_PUNCT = re.compile(r"[^\w\s.,]", re.UNICODE)


def normalize(text: str) -> str:
    """Lower-case, strip diacritics, unify alef/yaa/taa-marbuta forms, ASCII digits."""
    t = (text or "").translate(_AR_DIGITS)
    t = _TASHKEEL.sub("", t)
    t = re.sub("[إأآٱ]", "ا", t)
    t = t.replace("ى", "ي").replace("ة", "ه").replace("ؤ", "و").replace("ئ", "ي")
    t = t.lower()
    t = _PUNCT.sub(" ", t)
    t = re.sub(r"(?<=\d)[,](?=\d{3}\b)", "", t)  # 37,460 -> 37460
    return re.sub(r"\s+", " ", t).strip()


def tokens(text: str):
    return normalize(text).split()


def strip_al(tok: str) -> str:
    """Drop the definite article so 'الحديد' and 'حديد' match."""
    return tok[2:] if tok.startswith("ال") and len(tok) > 4 else tok
