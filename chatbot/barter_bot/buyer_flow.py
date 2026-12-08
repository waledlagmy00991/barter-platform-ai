"""Buyer search flow: every turn is parsed for every slot, questions are generated from
what is genuinely missing, and the search runs as soon as the message carries enough.

The contract this implements:
  1. extraction before questioning, on every turn, for every slot;
  2. no re-asking: a filled slot is never asked again, a correction silently replaces;
  3. questions come from the missing set, one at a time, and acknowledge what was just said;
  4. spoken numbers and units are understood (entities.py handles word numbers);
  5. a message that already carries material and quantity searches immediately;
  6. an unrecognised message gets one short line and one question about that one thing.

The search itself is injected: `search(action) -> result` where result exposes
`status`, `listings`, `filtered_out`. With no search wired, the flow still collects the
slots and returns the `search_listings` action for a backend to execute.
"""
from __future__ import annotations

import re

from . import entities as E
from .textnorm import normalize

HARD = ("material", "quantity")
SOFT = ("condition", "city", "budget")
MAX_QUESTIONS = 3
MAX_RESULTS = 5

# Family words that name a material but not a form. The options here are a starting
# point until the live listings can supply the forms that actually exist.
GENERIC_FAMILIES = {
    "حديد": ("تسليح", "خرده", "صاج", "مواسير"),
    "خشب": ("خشب ابيض", "كونتر", "موسكي"),
    "ورق": ("كرتون", "ورق ابيض", "ورق مقوي"),
    "بلاستيك": ("بلاستيك خام", "بلاستيك مجروش", "بلاستيك صلب"),
    "الومنيوم": ("خرده الومنيوم", "سبايك الومنيوم", "الواح الومنيوم"),
    "نحاس": ("اسلاك نحاس", "خرده نحاس", "مواسير نحاس"),
}

QUESTIONS = {
    "material": "بتدور على أنهي خامة؟",
    "quantity": "عايز كام؟ (مثال: 5 طن)",
    "condition": "الحالة إيه: جديد، مستعمل، ولا خردة؟",
    "city": "تدور في أنهي مدينة؟",
    "budget": "ميزانيتك كام؟ اكتب مبلغ، أو سيبها لو مفتوحة.",
}

SLOT_AR = {
    "material": "الخامة",
    "quantity": "الكمية",
    "condition": "الحالة",
    "city": "المدينة",
    "budget": "الميزانية",
}

BUY_CUES = ("عايز", "عاوز", "محتاج", "بدور", "بدور على", "ادور", "دورلي", "اشتري", "اشترى",
            "فين الاقي", "فين", "مطلوب", "محتاجين")


class BuyerFlow:
    def __init__(self, bot, search=None, composer=None, max_questions=MAX_QUESTIONS,
                 max_results=MAX_RESULTS):
        self.bot = bot
        self.search = search
        self.composer = composer
        self.max_questions = max_questions
        self.max_results = max_results

    # ------------------------------------------------------------------ entry points
    def start(self, sess, text=""):
        from .dialogue import Reply  # deferred: dialogue imports this module

        sess.flow, sess.step, sess.options = "search_buy", None, []
        sess.slots = {"_asked": [], "_assumed": []}
        if text:
            self.absorb(sess, text)
        # A message that already carries a quantity is specific enough to search as soon
        # as the material is clear; soft slots are only asked in an exploratory conversation.
        sess.slots["_deep"] = not self._filled(sess.slots, "quantity")
        return self.advance(sess)

    def handle(self, sess, text):
        self.absorb(sess, text)
        return self.advance(sess)

    def button(self, sess, b):
        kind, _, val = b.partition(":")
        if kind == "fam" and val:
            self.absorb(sess, val)
            sess.step = None
            return self.advance(sess)
        if kind == "cond":
            sess.slots["condition"] = val
            sess.step = None
            return self.advance(sess)
        return self.bot._r(sess, ["الزرار ده مش متاح دلوقتي."], state=sess.step or "search_buy")

    # ------------------------------------------------------------------ extraction
    def absorb(self, sess, text):
        """Parse every slot out of this turn. A value found here replaces the old one."""
        s = sess.slots
        s["_last_message"] = text
        q = E.extract_quantity(text)
        if q:
            s["quantity"] = q
        price = E.extract_price(text)
        if price:
            s["budget"] = price
        cond = E.extract_condition(text)
        if cond:
            s["condition"] = cond
        city = E.extract_city(text, bare_ok=False)
        if city:
            s["city"] = city
        phrase = self.material_phrase(text)
        if phrase:
            old = (s.get("material") or {}).get("text", "")
            if old and _is_family(old) and not _is_family(phrase):
                phrase = f"{old} {phrase}"
            s["material"] = {"text": phrase}

    def material_phrase(self, text):
        """The material words in the message, with numbers, units, cities and condition words removed."""
        phrase = self.bot._material_text(text)
        if not phrase:
            return ""
        # Keep only words the bot knows as materials (or a known family), so a question
        # word like "عندك" never ends up inside the search term.
        kept = [w for w in phrase.split()
                if E.strip_al(w) in self.bot.clf.lexicon or w in GENERIC_FAMILIES
                or E.strip_al(w) in GENERIC_FAMILIES]
        return " ".join(kept)

    # ------------------------------------------------------------------ driving
    def advance(self, sess):
        s = sess.slots
        if self._vague(s) and "family" not in s["_asked"]:
            return self._ask_family(sess)
        missing = [f for f in HARD if not self._filled(s, f)]
        if missing:
            if self._questions_left(sess):
                return self._ask(sess, missing[0])
            s["_assumed"].append(missing[0])
            return self._run_search(sess)
        if not s.get("_deep"):
            return self._run_search(sess)
        for field in SOFT:
            if not self._filled(s, field) and self._questions_left(sess):
                return self._ask(sess, field)
        return self._run_search(sess)

    def _filled(self, s, field):
        value = s.get(field)
        if field == "material":
            return bool(value and value.get("text"))
        if field == "quantity":
            return bool(value and value.get("value"))
        return bool(value)

    def _vague(self, s):
        return _is_family((s.get("material") or {}).get("text", "")) and not s.get("condition")

    def _questions_left(self, sess):
        return len(sess.slots["_asked"]) < self.max_questions

    def _ask(self, sess, field):
        from .dialogue import btn

        sess.slots["_asked"].append(field)
        sess.step = field
        ack = self._ack(sess)
        buttons = []
        if field == "condition":
            buttons = [btn("cond:new", "جديد"), btn("cond:used", "مستعمل"), btn("cond:scrap", "خردة")]
        return self.bot._r(sess, [(ack + QUESTIONS[field]).strip()], buttons, field)

    def _ask_family(self, sess):
        from .dialogue import btn

        s = sess.slots
        s["_asked"].append("family")
        sess.step = "material"
        word = normalize(s["material"]["text"]).split()[0]
        options = GENERIC_FAMILIES.get(word) or GENERIC_FAMILIES.get(E.strip_al(word)) or ()
        labels = " ولا ".join(options) if options else ""
        question = f"ال{word} {labels}؟" if labels else QUESTIONS["material"]
        buttons = [btn("fam:" + o, o) for o in options]
        return self.bot._r(sess, [(self._ack(sess) + question).strip()], buttons, "material")

    def _ack(self, sess):
        """One short acknowledgement of what the user just gave, or nothing."""
        s = sess.slots
        parts = []
        if self._filled(s, "material"):
            parts.append(s["material"]["text"])
        if self._filled(s, "quantity"):
            q = s["quantity"]
            parts.append(f"{_num(q['value'])} {q.get('unit') or ''}".strip())
        if self._filled(s, "city"):
            parts.append(s["city"])
        if self._filled(s, "condition"):
            parts.append({"new": "جديد", "used": "مستعمل", "scrap": "خردة"}[s["condition"]])
        return ("تمام، " + "، ".join(parts) + ". ") if parts else ""

    # ------------------------------------------------------------------ search
    def action(self, sess, relax=()):
        s = sess.slots
        act = {
            "type": "search_listings",
            "material": _display_material(s["material"]["text"]),
            "catalogue_item": None,
            "city": None if "city" in relax else s.get("city"),
            "quantity": None if "quantity" in relax else s.get("quantity"),
            # The buyer's own sentence, for the AI service's parser. Not used by text search.
            "text": s.get("_last_message") or "",
        }
        if s.get("condition") and "condition" not in relax:
            act["condition"] = s["condition"]
        if s.get("budget") and "budget" not in relax:
            act["max_price"] = s["budget"]
        return act

    def _run_search(self, sess):
        s = sess.slots
        if self.search is None:
            act = self.action(sess)
            return self._stay(sess, [self._summary_text(sess) + "هبعت طلب البحث للمنصة."], act)

        tried = []
        for relax in ((), ("condition",), ("condition", "city"), ("condition", "city", "budget")):
            act = self.action(sess, relax)
            result = self.search(act)
            if result is None:
                return self._stay(sess, ["البحث في إعلانات المنصة مش متاح دلوقتي."],
                                  self.action(sess))
            if result.status == "ok":
                return self._show(sess, result, relax)
            if result.status == "empty" and getattr(result, "filtered_out", 0):
                loose = self.search(self.action(sess, tuple(relax) + ("quantity",)))
                if loose is not None and loose.status == "ok":
                    return self._show(sess, loose, tuple(relax) + ("quantity",))
            if result.status in ("unavailable", "bad_response", "unknown_material"):
                return self._stay(sess, ["مش قادر أوصل لبيانات الإعلانات دلوقتي."],
                                  self.action(sess))
            tried.append(relax)

        closest = self.search(self.action(sess, ("condition", "city", "budget", "quantity")))
        if closest is not None and closest.status == "ok":
            return self._show(sess, closest, ("condition", "city", "budget", "quantity"), nothing=True)
        return self._stay(sess, [self._summary_text(sess) + "مفيش حاجة متاحة تطابق طلبك دلوقتي."],
                          self.action(sess))

    def _show(self, sess, result, relax, nothing=False):
        s = sess.slots
        lines = []
        if nothing:
            lines.append(self._summary_text(sess) + "مفيش مطابق كامل، وأقرب حاجة متاحة:")
        elif relax:
            dropped = "، ".join(SLOT_AR[f] for f in relax if f in SLOT_AR)
            lines.append(self._summary_text(sess) + f"مفيش مطابق كامل، وسيبت {dropped} على جنب:")
        else:
            lines.append(self._summary_text(sess) + f"لقيت {len(result.listings)} إعلان:")
        for i, listing in enumerate(result.listings[: self.max_results], start=1):
            lines.append(f"{i}) {_listing_line(listing)}")
        if self.composer is not None:
            closest = list(result.listings) if (relax or nothing) else []
            composed = self.composer.phrase(s.get("_last_message", ""), s, result,
                                            fallback=lines, closest=closest)
            if composed.source == "model":
                lines = [line for line in composed.text.splitlines() if line.strip()]
        return self._stay(sess, lines, self.action(sess))

    def _stay(self, sess, lines, action):
        """Answer, keep the slots, and stay in search mode so a correction re-runs the search."""
        from .dialogue import Reply  # deferred: dialogue imports this module

        sess.step = None
        sess.options = []
        return Reply(text=list(lines), buttons=[], action=action, state="search_buy")

    def _summary_text(self, sess):
        s = sess.slots
        bits = []
        if self._filled(s, "material"):
            bits.append(_display_material(s["material"]["text"]))
        if self._filled(s, "quantity"):
            q = s["quantity"]
            bits.append(f"{_num(q['value'])} {q.get('unit') or ''}".strip())
        if self._filled(s, "city"):
            bits.append(s["city"])
        return ("، ".join(bits) + ". ") if bits else ""


_SIZE_TAIL = re.compile(r"(?:\s+(?:مم|سم|مللي|مل|م|بوصة|بوصه|متر))+$")
_DIGIT_TAIL = re.compile(r"\s+\d+(?:[.,]\d+)?$")


def _display_material(text):
    """The extractor keeps a size with no number ("حديد تسليح مم"); drop it for the buyer
    and for the search term, since it matches no listing title."""
    cleaned = _SIZE_TAIL.sub("", text or "").strip()
    cleaned = _DIGIT_TAIL.sub("", cleaned).strip()
    return cleaned or (text or "").strip()


def _is_family(text):
    words = normalize(text).split()
    return len(words) == 1 and (words[0] in GENERIC_FAMILIES or E.strip_al(words[0]) in GENERIC_FAMILIES)


def _num(value):
    return int(value) if float(value).is_integer() else value


def _listing_line(listing):
    bits = [listing.title or ""]
    if listing.price is not None:
        bits.append(f"{_num(listing.price)} جنيه" + (f"/{listing.unit}" if listing.unit else ""))
    if listing.quantity_available is not None:
        bits.append(f"متاح {_num(listing.quantity_available)}" + (f" {listing.unit}" if listing.unit else ""))
    if listing.city:
        bits.append(listing.city)
    return " — ".join(b for b in bits if b)


def looks_like_buy(bot, text):
    """A buy request the classifier missed: a material word plus a buy cue or a quantity."""
    normalized = normalize(text)
    words = normalized.split()
    has_material = any(E.strip_al(w) in bot.clf.lexicon or w in GENERIC_FAMILIES for w in words)
    if not has_material:
        return False
    has_cue = any(cue in normalized for cue in BUY_CUES)
    has_quantity = E.extract_quantity(text) is not None
    has_city = E.extract_city(text, bare_ok=False) is not None
    return has_cue or has_quantity or has_city
