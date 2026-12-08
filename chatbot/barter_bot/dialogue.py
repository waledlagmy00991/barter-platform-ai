"""Dialogue manager: intent routing plus one-question-at-a-time slot filling.

Rules the bot follows (from the product owner's UX notes):
- no chatter and no "draft/test" wording; ask exactly one needed question at a time;
- finish with a clean listing summary (title, description, price reference) and confirm/edit/cancel buttons;
- never invent a price: a price reference is shown only when the catalogue matches item AND unit,
  and the wording is always "position against published asking prices", never "fair" or "overpriced".
"""
import re
import time
from dataclasses import dataclass, field

from . import entities as E
from .buyer_flow import BuyerFlow, looks_like_buy
from .intent import IntentClassifier
from .listing_check import check_listing
from .retrieval import PriceRetriever, published_slices
from .textnorm import normalize

INTENT_FLOOR = 0.40      # below this the bot asks the user to rephrase instead of guessing
CANCEL_FLOOR = 0.60      # mid-flow, an interruption must be this confident to abort a half-filled form
CAVEAT = "الأسعار دي معروضة ومنشورة في مصادر إخبارية، مش أسعار صفقات فعلية، وممكن تختلف في الضريبة والنقل."
TAX_AR = {"unknown": "الضريبة غير موضحة في المصدر", "VAT-included": "شامل الضريبة",
          "VAT-excluded (14% noted)": "غير شامل الضريبة (14%)"}
TIER_AR = {"published-guide": "قائمة منشورة", "market-list": "قائمة سوق", "factory/distributor-guide": "مصنع/موزع",
           "bulk>=30t-incl-transport": "+30 طن شامل النقل", "quarry-ex-transport": "محجر بدون نقل",
           "factory-exworks-official": "أرض المصنع (رسمي)", "wholesale-guide-official": "جملة (رسمي)",
           "consumer-guide-official": "مستهلك (رسمي)", "factory-average": "متوسط المصنع", "consumer-average": "متوسط المستهلك"}
COND_AR = {"new": "جديد", "used": "مستعمل", "scrap": "خردة"}
FIELD_AR = {"material": "الخامة", "quantity": "الكمية", "condition": "الحالة", "price": "السعر",
            "city": "المدينة", "phone": "رقم التليفون"}
ORDER = ["material", "quantity", "condition", "price", "city", "phone"]


def fmt(n):
    n = float(n)
    return f"{int(n):,}" if n == int(n) else f"{n:,.2f}"


@dataclass
class Session:
    flow: str | None = None            # create_listing | price_lookup | price_check | search_buy | barter_swap
    step: str | None = None            # slot being asked, or "confirm" / "edit_which" / "pick_item" / "pick_unit"
    slots: dict = field(default_factory=dict)
    options: list = field(default_factory=list)
    pending_unit: str | None = None
    touched: float = field(default_factory=time.time)


@dataclass
class Reply:
    text: list
    buttons: list = field(default_factory=list)
    intent: str | None = None
    confidence: float | None = None
    action: dict | None = None
    state: str = "idle"

    def to_dict(self):
        return {"replies": self.text, "buttons": self.buttons, "intent": self.intent,
                "confidence": None if self.confidence is None else round(self.confidence, 3),
                "action": self.action, "state": self.state}


def btn(i, label):
    return {"id": i, "label": label}


class Bot:
    def __init__(self, retriever: PriceRetriever, classifier: IntentClassifier, search=None,
                 composer=None):
        self.ret, self.clf = retriever, classifier
        self.buyer = BuyerFlow(self, search, composer)

    # ---------------------------------------------------------------- public
    def handle(self, sess: Session, text: str, button: str | None = None) -> Reply:
        sess.touched = time.time()
        text = (text or "").strip()[:500]
        if button:
            return self._button(sess, button)
        if not text:
            return self._r(sess, ["ابعتلي رسالة نصية من فضلك."])
        if sess.flow and sess.step:
            intent, conf = self.clf.predict(text)
            if intent == "cancel" and conf >= CANCEL_FLOOR and len(normalize(text).split()) <= 5:
                return self._cancel(sess)
            return self._continue(sess, text)
        intent, conf = self.clf.predict(text, INTENT_FLOOR)
        r = self._route(sess, intent, text)
        r.intent, r.confidence = intent, conf
        return r

    # ---------------------------------------------------------------- idle routing
    def _route(self, sess, intent, text):
        if sess.flow == "search_buy" and sess.slots and intent in ("unknown", "edit", "search_buy"):
            return self.buyer.handle(sess, text)
        if intent == "greeting":
            return self._r(sess, ["أهلاً بيك. أقدر أساعدك تنزل إعلان بيع، تعرف سعر خامة منشور، تقارن سعرك، تدور على خامة، أو تعمل عرض مقايضة."],
                           self._menu())
        if intent == "thanks":
            return self._r(sess, ["العفو."])
        if intent == "help":
            return self._r(sess, ["أقدر أعمل الآتي:\n١. تنزيل إعلان بيع\n٢. سعر منشور لخامة\n٣. مقارنة سعرك بالأسعار المنشورة\n٤. البحث عن خامة\n٥. عرض مقايضة"],
                           self._menu())
        if intent == "out_of_scope":
            return self._r(sess, ["ده برّه اللي أقدر أساعد فيه. أنا مخصص لخامات البناء على منصة المقايضة."], self._menu())
        if intent == "cancel":
            return self._r(sess, ["مفيش حاجة شغالة دلوقتي أوقفها."])
        if intent == "edit":
            return self._r(sess, ["مفيش إعلان مفتوح أعدله. قولي لو عايز تنزل إعلان جديد."], self._menu())
        if intent == "search_buy":
            return (self.buyer.handle(sess, text) if sess.flow == "search_buy" and sess.slots
                    else self.buyer.start(sess, text))
        if intent == "unknown" and sess.flow == "search_buy" and sess.slots:
            return self.buyer.handle(sess, text)
        if intent == "unknown" and looks_like_buy(self, text):
            return self.buyer.start(sess, text)
        if intent == "unknown":
            return self._r(sess, ["مفهمتش قصدك. تقصد إيه: إعلان بيع، سعر، مقارنة سعر، بحث، ولا مقايضة؟"], self._menu())
        if intent in ("price_check", "price_lookup") and looks_like_buy(self, text) and E.extract_quantity(text):
            return self.buyer.start(sess, text)
        sess.flow, sess.slots, sess.options, sess.pending_unit = intent, {}, [], None
        self._prefill(sess, text)
        if sess.flow in ("price_lookup", "price_check") and sess.slots.get("_prefill") == "unknown":
            return self._reset(sess, ["الصنف ده مش موجود في مرجع الأسعار المنشورة عندي، فمش هقدر أقولك سعره أو أقارن بيه."])
        return self._advance(sess)

    def _menu(self):
        return [btn("flow:create_listing", "إعلان بيع"), btn("flow:price_lookup", "سعر خامة"),
                btn("flow:price_check", "قارن سعري"), btn("flow:search_buy", "دوّر على خامة"),
                btn("flow:barter_swap", "مقايضة")]

    # ---------------------------------------------------------------- slot prefill from the first message
    def _prefill(self, sess, text):
        s = sess.slots
        q = E.extract_quantity(text)
        if q:
            s["quantity"] = q
        price = E.extract_price(text)
        if price:
            s["price"] = price
        c = E.extract_condition(text)
        if c:
            s["condition"] = c
        city = E.extract_city(text, bare_ok=False)
        if city:
            s["city"] = city
        ph = E.extract_phone(text)
        if ph:
            s["phone"] = ph
        if sess.flow == "barter_swap":
            self._prefill_barter(sess, text)
            return
        u = E.extract_unit(text)
        if u and "quantity" not in s:
            s["_unit"] = u
        mat_text = self._material_text(text)
        # only treat leftover words as a material when at least one is a known material word; otherwise the
        # message named no material ("عايز اقارن سعري") and the bot asks for it
        if mat_text and any(E.strip_al(w) in self.clf.lexicon for w in mat_text.split()):
            s["_prefill"] = self._set_material(sess, mat_text, quiet=True)

    def _prefill_barter(self, sess, text):
        """Split "<give> ب <want>" at the first separator word (or a ب attached to a material word)."""
        words = normalize(text).split()
        seps = {"ب", "مقابل", "بدل", "بدله", "مع", "علي", "بـ"}
        cut = None
        for i, w in enumerate(words):
            if w in seps and i > 0:
                cut, skip = i, 1
                break
            if w.startswith("ب") and len(w) > 3 and E.strip_al(w[1:]) in self.clf.lexicon and i > 0:
                cut, skip = i, 0
                break
        if cut is None:
            return
        give = " ".join(words[:cut])
        want = " ".join(([words[cut][1:]] if skip == 0 else []) + words[cut + 1:])
        for key, part in (("give", give), ("want", want)):
            mt = self._material_text(part)
            if mt and any(E.strip_al(w) in self.clf.lexicon for w in mt.split()):
                r = self.ret.resolve(mt)
                sess.slots[key] = {"text": r.item.name if r.status == "answer" else mt,
                                   "ref": r.item.name if r.status == "answer" else None}

    def _material_text(self, text):
        t = E.QTY_RE.sub(" ", normalize(text))
        t = E.PRICE_RE.sub(" ", t)
        t = re.sub(r"\d+(\.\d+)?", " ", t)
        words = [w for w in t.split() if E.extract_unit(w) is None and E.strip_al(w) not in {E.strip_al(x) for x in E.STOPWORDS}
                 and w not in E._NEW | E._USED | E._SCRAP]
        city = E.extract_city(text, bare_ok=False)
        if city:
            cw = set(city.split()) | {"في"}
            words = [w for w in words if w not in cw]
        return " ".join(words).strip()

    def _set_material(self, sess, mat_text, quiet=False):
        """Resolve free text to a catalogue item. Returns 'ok' | 'clarify' | 'unknown'."""
        s = sess.slots
        unit = (s.get("quantity") or {}).get("unit") or s.get("_unit")
        res = self.ret.resolve(mat_text, unit)
        if res.status == "answer":
            s["material"] = {"text": res.item.name, "item": res.item, "unit": res.unit}
            if "quantity" in s and s["quantity"]["unit"] == "متر؟":
                s["quantity"]["unit"] = res.unit
            return "ok"
        if res.status == "clarify":
            sess.options, sess.step = res.options, ("pick_unit" if res.item else "pick_item")
            sess.pending_unit = res.item.name if res.item else None
            s["_clarify"] = res
            return "clarify"
        # not in the catalogue
        if res.item is not None:     # item exists but not in that unit: tell the user, keep item
            s["_note"] = res.reason
            only = sorted(res.item.units)
            s["material"] = {"text": res.item.name, "item": res.item, "unit": only[0] if len(only) == 1 else None,
                             "unit_conflict": True}
            if sess.flow in ("create_listing", "price_check"):
                s.pop("quantity", None)     # the unit the user gave does not exist for this item: ask again
                s["material"].pop("unit_conflict")
            return "ok"
        if sess.flow in ("create_listing", "search_buy", "barter_swap") and mat_text:
            s["material"] = {"text": mat_text, "item": None, "unit": None}
            s["_note"] = "الخامة دي مش في مرجع الأسعار المنشورة، فهكمل من غير مقارنة سعر."
            return "ok"
        return "unknown"

    # ---------------------------------------------------------------- continue a flow
    def _continue(self, sess, text):
        step, s = sess.step, sess.slots
        if sess.flow == "search_buy":
            return self.buyer.handle(sess, text)
        if step in ("pick_item", "pick_unit"):
            return self._pick(sess, text)
        if step == "edit_which":
            for f, ar in FIELD_AR.items():
                if normalize(ar) in normalize(text) or f in normalize(text):
                    return self._ask_edit(sess, f)
            return self._r(sess, ["أنهي حاجة تعدلها؟"], self._edit_buttons(), step)
        if step == "confirm":
            n = normalize(text)
            if re.search(r"\b(تمام|نشر|اه|ايوه|اكد|تاكيد|موافق|ok|yes)\b", n):
                return self._confirm(sess)
            if re.search(r"عدل|غير|تعديل", n):
                sess.step = "edit_which"
                return self._r(sess, ["أنهي حاجة تعدلها؟"], self._edit_buttons(), "edit_which")
            return self._r(sess, ["أأكد الإعلان ولا تعدل حاجة؟"], self._confirm_buttons(), "confirm")
        return self._fill(sess, step, text)

    def _fill(self, sess, step, text):
        s = sess.slots
        if step == "material" or step in ("give", "want"):
            if step in ("give", "want"):
                mt = self._material_text(text)
                if not mt:
                    return self._r(sess, [self._question(sess, step)], state=step)
                r = self.ret.resolve(mt)
                s[step] = {"text": r.item.name if r.status == "answer" else mt, "ref": r.item.name if r.status == "answer" else None}
                return self._advance(sess)
            mt = self._material_text(text)
            if not mt:
                return self._r(sess, ["اكتبلي اسم الخامة (مثال: حديد عز، أسمنت السويس، رمل ناعم)."], state=step)
            st = self._set_material(sess, mt)
            if st == "clarify":
                return self._ask_clarify(sess)
            if st == "unknown":
                return self._r(sess, ["الخامة دي مش موجودة في مرجع الأسعار المنشورة عندي. جرّب اسم تاني أو قولي تلغي."], state=step)
            return self._advance(sess)
        if step == "quantity":
            q = E.extract_quantity(text)
            if not q:
                m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*", normalize(text))
                unit = (s.get("material") or {}).get("unit")
                if m and unit:
                    q = {"value": float(m.group(1)), "unit": unit, "raw_unit": unit}
                elif m:
                    s["_qty_value"] = float(m.group(1))
                    return self._r(sess, ["بأنهي وحدة؟ (طن، كيلو، متر مكعب، متر مربع...)"], state="quantity")
            if not q and "_qty_value" in s:
                u = E.UNIT_SURFACE.get(normalize(text).strip())
                if u:
                    q = {"value": s.pop("_qty_value"), "unit": u, "raw_unit": text}
            if not q or q["value"] <= 0:
                return self._r(sess, ["اكتب الكمية بالرقم والوحدة، مثال: 10 طن."], state="quantity")
            return self._set_quantity(sess, q)
        if step == "condition":
            c = E.extract_condition(text)
            if not c:
                return self._r(sess, ["الحالة إيه؟"], [btn("cond:new", "جديد"), btn("cond:used", "مستعمل"), btn("cond:scrap", "خردة")], "condition")
            s["condition"] = c
            return self._advance(sess)
        if step == "price":
            p = E.extract_price(text)
            if p is None:
                m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*", normalize(text))
                p = float(m.group(1)) if m else None
            if p is None or p <= 0:
                return self._r(sess, ["اكتب السعر بالجنيه، رقم بس."], state="price")
            s["price"] = p
            return self._advance(sess)
        if step == "city":
            c = E.extract_city(text)
            if not c:
                raw = normalize(text)
                if len(raw.split()) > 3 or re.search(r"\d", raw):
                    return self._r(sess, ["اكتب اسم المدينة أو المحافظة بس."], state="city")
                c = raw
            s["city"] = c
            return self._advance(sess)
        if step == "phone":
            if re.search(r"تخطي|بلاش|مش عايز|لا", normalize(text)):
                s["phone"] = None
                return self._advance(sess)
            ph = E.extract_phone(text)
            if not ph:
                return self._r(sess, ["الرقم مش مظبوط. اكتب رقم موبايل مصري (مثال 01012345678) أو اكتب تخطي."], state="phone")
            s["phone"] = ph
            return self._advance(sess)
        return self._reset(sess, ["حصلت لخبطة، نبدأ من الأول."])

    def _set_quantity(self, sess, q):
        s = sess.slots
        mat = s.get("material") or {}
        if q["unit"] == "متر؟":
            u = mat.get("unit")
            if u in ("متر مكعب", "متر مربع", "متر طولي"):
                q["unit"] = u
            else:
                return self._r(sess, ["متر مكعب ولا متر مربع؟"],
                               [btn("unit:متر مكعب", "متر مكعب"), btn("unit:متر مربع", "متر مربع")], "quantity")
        item = mat.get("item")
        if item is not None and q["unit"] not in item.units and sess.flow in ("create_listing", "price_check"):
            return self._r(sess, [f"{mat['text']} متسعّر في المرجع بوحدة {'، '.join(sorted(item.units))}. اكتب الكمية بإحدى الوحدات دي."], state="quantity")
        s["quantity"] = q
        if item is not None and mat.get("unit") is None:
            mat["unit"] = q["unit"]
        return self._advance(sess)

    # ---------------------------------------------------------------- clarification picks
    def _ask_clarify(self, sess):
        res = sess.slots.get("_clarify")
        sess.step = "pick_unit" if res.item else "pick_item"
        return self._r(sess, [res.reason], [btn("opt:" + o, o) for o in res.options], sess.step)

    def _pick(self, sess, text):
        s = sess.slots
        res = s.get("_clarify")
        n = normalize(text)
        choice = None
        if sess.step == "pick_unit":
            u = E.UNIT_SURFACE.get(n.strip())
            choice = next((o for o in sess.options if normalize(o) == n or (u and E.canon(o) == u)), None) if False else None
            for o in sess.options:
                if normalize(o) == n or E.UNIT_SURFACE.get(n.strip()) == o:
                    choice = o
            if choice:
                s["quantity"] = s.get("quantity") or None
                s.pop("_clarify", None)
                s["material"] = {"text": res.item.name, "item": res.item, "unit": choice}
                if s.get("quantity") is None:
                    s.pop("quantity")
                sess.step = None
                return self._advance(sess)
        else:
            mt = self._material_text(text)
            for o in sess.options:
                if normalize(o) == n or (mt and normalize(o).endswith(mt)):
                    choice = o
                    break
            if choice is None and mt:
                r = self.ret.resolve(mt)
                if r.status == "answer":
                    choice = r.item.name
            if choice:
                s.pop("_clarify", None)
                sess.step = None
                st = self._set_material(sess, choice)
                if st == "clarify":
                    return self._ask_clarify(sess)
                return self._advance(sess)
        return self._r(sess, ["اختار واحد من الاختيارات دي:"], [btn("opt:" + o, o) for o in sess.options], sess.step)

    # ---------------------------------------------------------------- buttons
    def _button(self, sess, b):
        kind, _, val = b.partition(":")
        if kind == "flow" and val == "search_buy":
            return self.buyer.start(sess, "")
        if sess.flow == "search_buy":
            return self.buyer.button(sess, b)
        if kind == "flow":
            sess.flow, sess.step, sess.slots, sess.options = val, None, {}, []
            return self._advance(sess)
        if kind == "opt" and sess.step in ("pick_item", "pick_unit"):
            return self._pick(sess, val)
        if kind == "cond" and sess.step == "condition":
            return self._fill(sess, "condition", val)
        if kind == "unit" and sess.step == "quantity":
            return self._fill(sess, "quantity", f"{fmt(sess.slots.get('_qty_value', 1))} {val}") if "_qty_value" in sess.slots else self._r(sess, ["اكتب الكمية بالرقم والوحدة."], state="quantity")
        if kind == "confirm" and sess.step == "confirm":
            return self._confirm(sess)
        if kind == "edit" and sess.step in ("confirm", "edit_which"):
            if val:
                return self._ask_edit(sess, val)
            sess.step = "edit_which"
            return self._r(sess, ["أنهي حاجة تعدلها؟"], self._edit_buttons(), "edit_which")
        if kind == "cancel":
            return self._cancel(sess)
        return self._r(sess, ["الزرار ده مش متاح دلوقتي."], state=sess.step or "idle")

    def _edit_buttons(self):
        return [btn("edit:" + f, ar) for f, ar in FIELD_AR.items() if f != "phone"] + [btn("edit:phone", FIELD_AR["phone"])]

    def _confirm_buttons(self):
        return [btn("confirm:", "تأكيد ✅"), btn("edit:", "تعديل ✏️"), btn("cancel:", "إلغاء ❌")]

    def _ask_edit(self, sess, f):
        sess.slots.pop(f, None)
        if f == "material":
            sess.slots.pop("quantity", None)
        sess.step = None
        sess.slots["_edit_return"] = True
        return self._advance(sess)

    # ---------------------------------------------------------------- driving the flow
    def _needed(self, sess):
        if sess.flow == "create_listing":
            return ORDER
        if sess.flow == "price_check":
            return ["material", "quantity", "condition", "price"]
        if sess.flow == "price_lookup":
            return ["material"]
        if sess.flow == "search_buy":
            return ["material"]
        if sess.flow == "barter_swap":
            return ["give", "want"]
        return []

    def _advance(self, sess):
        s = sess.slots
        if s.get("_clarify") and sess.step in ("pick_item", "pick_unit"):
            return self._ask_clarify(sess)
        for f in self._needed(sess):
            if f == "phone" and "phone" in s:
                continue
            if f not in s or s[f] is None:
                if f == "phone" and s.get("phone", 0) is None:
                    continue
                sess.step = f
                note = s.pop("_note", None)
                q = self._question(sess, f)
                return self._r(sess, ([note] if note else []) + [q], self._buttons_for(f), f)
        return self._complete(sess)

    def _question(self, sess, f):
        s = sess.slots
        mat = (s.get("material") or {}).get("text", "")
        unit = (s.get("quantity") or {}).get("unit") or (s.get("material") or {}).get("unit") or "الوحدة"
        return {
            "material": "الخامة إيه؟" if sess.flow != "search_buy" else "بتدور على أنهي خامة؟",
            "quantity": f"الكمية كام؟ (مثال: 10 {unit if unit != 'الوحدة' else 'طن'})",
            "condition": "الحالة إيه؟",
            "price": f"سعرك كام للـ{unit}؟" if unit != "الوحدة" else "سعرك كام؟",
            "city": "الخامة موجودة في أنهي مدينة؟",
            "phone": "رقم التليفون للتواصل؟ ممكن تكتب تخطي.",
            "give": "عندك أنهي خامة للمقايضة؟",
            "want": "وعايز تاخد مقابلها إيه؟",
        }[f]

    def _buttons_for(self, f):
        if f == "condition":
            return [btn("cond:new", "جديد"), btn("cond:used", "مستعمل"), btn("cond:scrap", "خردة")]
        return []

    def _complete(self, sess):
        flow, s = sess.flow, sess.slots
        if flow == "price_lookup":
            return self._finish_lookup(sess)
        if flow == "price_check":
            return self._finish_check(sess)
        if flow == "search_buy":
            m = s["material"]
            act = {"type": "search_listings", "material": m["text"], "catalogue_item": m["item"].name if m.get("item") else None,
                   "city": s.get("city"), "quantity": s.get("quantity")}
            msg = f"تمام، بدوّر على {m['text']}" + (f" في {s['city']}" if s.get("city") else "") + "."
            return self._reset(sess, [msg], action=act)
        if flow == "barter_swap":
            g, w = s["give"], s["want"]
            act = {"type": "barter_offer", "give": g["text"], "want": w["text"], "quantity": s.get("quantity")}
            return self._reset(sess, [f"عرض المقايضة: {g['text']} مقابل {w['text']}. هتتبعت للمنصة عشان تتطابق مع عروض تانية."], action=act)
        # create_listing: summary + confirm
        sess.step = "confirm"
        s.pop("_edit_return", None)
        return self._r(sess, self._summary(sess), self._confirm_buttons(), "confirm")

    # ---------------------------------------------------------------- price answers
    def _finish_lookup(self, sess):
        m = sess.slots["material"]
        item, unit = m.get("item"), m.get("unit")
        q = sess.slots.get("quantity")
        if m.get("unit_conflict"):
            return self._reset(sess, [sess.slots.get("_note", "الوحدة مش مطابقة لمرجع الأسعار.")])
        if item is None:
            return self._reset(sess, ["الصنف ده مش موجود في مرجع الأسعار المنشورة، فمش هقدر أديك سعر."])
        unit = unit or (q or {}).get("unit")
        rng = published_slices(item, unit) if unit else None
        if not rng:
            return self._reset(sess, [f"مفيش سعر منشور مؤكد لـ{item.name} بوحدة {unit}."])
        return self._reset(sess, [self._range_text(item.name, unit, rng)], action={
            "type": "price_reference", "item": item.name, "unit": unit, "slices": rng})

    def _range_text(self, name, unit, slices):
        lines = [f"{name} (لكل {unit}) - الأسعار المنشورة:"]
        for sl in slices[:4]:
            body = fmt(sl["low"]) if sl["low"] == sl["high"] else f"{fmt(sl['low'])} إلى {fmt(sl['high'])}"
            d = sl["dates"][-1] if sl["dates"] else "بدون تاريخ"
            lines.append(f"- {body} جنيه | {TIER_AR.get(sl['tier'], sl['tier'])} | {TAX_AR.get(sl['tax'], sl['tax'])} | "
                         f"{'، '.join(sl['sources'])} | {d}")
        if len(slices) > 4:
            lines.append("- وفئة تانية" if len(slices) == 5 else f"- و{len(slices) - 4} فئات تانية")
        lines.append(CAVEAT)
        return "\n".join(lines)

    def _finish_check(self, sess):
        s = sess.slots
        m, q, cond, price = s["material"], s["quantity"], s["condition"], s["price"]
        return self._reset(sess, [self._verdict_text(m, q, cond, price)])

    def _verdict_text(self, m, q, cond, price):
        item = m.get("item")
        if item is None:
            return "الصنف ده مش موجود في مرجع الأسعار المنشورة، فمش هقدر أقارن سعرك."
        unit = q["unit"]
        if unit not in item.units:
            return f"{item.name} متسعّر بوحدة {'، '.join(sorted(item.units))} بس، فمش هقدر أقارن بـ{unit}."
        if cond not in ("new", "scrap"):
            return "المرجع بتاعي للخامات الجديدة وخردة الدليل بس. مفيش مرجع منشور للمستعمل، فمش هقارن."
        row = item.units[unit][0]
        res = check_listing(self.ret.rows, {"category": row.category, "item": row.item, "unit": unit, "price": price,
                                            "condition": cond})
        slices = published_slices(item, unit)
        if cond == "new" and len(slices) > 1 and res["status"] != "guide_only":
            return self._per_slice(item, unit, price, slices)
        if res["status"] in ("abstain", "guide_only") or len(slices) != 1:
            why = ("المصادر مختلفة في الفئة أو الضريبة، ومينفعش أدمجها في نطاق واحد" if len(slices) != 1 or res["status"] == "abstain"
                   else "المرجع تقريبي بس")
            tail = ("\n" + self._range_text(item.name, unit, slices)) if slices else ""
            return f"مقدرش أحكم على سعرك بدقة: {why}.{tail}"
        sl = slices[0]
        word = {"within_published_range": "داخل", "above_published_range": "أعلى من", "below_published_range": "أقل من"}[res["status"]]
        return (f"سعرك {fmt(price)} جنيه لكل {unit} {word} نطاق الأسعار المنشورة لـ{item.name} "
                f"({fmt(sl['low'])}–{fmt(sl['high'])}، {TAX_AR.get(sl['tax'], sl['tax'])}).\n{CAVEAT}")

    def _per_slice(self, item, unit, price, slices):
        """Position against each published slice separately; slices with different tax/tier are never merged."""
        lines = [f"سعرك {fmt(price)} جنيه لكل {unit}. المصادر مختلفة في الفئة أو الضريبة، فده موقعه من كل فئة لوحدها:"]
        for sl in slices[:4]:
            rg = fmt(sl["low"]) if sl["low"] == sl["high"] else f"{fmt(sl['low'])}–{fmt(sl['high'])}"
            pos = "داخل" if sl["low"] <= price <= sl["high"] else ("أعلى من" if price > sl["high"] else "أقل من")
            lines.append(f"- {pos} المنشور ({rg}) | {TIER_AR.get(sl['tier'], sl['tier'])} | {TAX_AR.get(sl['tax'], sl['tax'])}")
        lines.append(CAVEAT)
        return "\n".join(lines)

    # ---------------------------------------------------------------- listing summary / confirm
    def _summary(self, sess):
        s = sess.slots
        m, q = s["material"], s["quantity"]
        cond = COND_AR[s["condition"]]
        title = f"{m['text']} {cond} - {fmt(q['value'])} {q['unit']}"
        lines = ["ملخص الإعلان:", f"العنوان: {title}",
                 f"الوصف: {m['text']} {cond}، الكمية {fmt(q['value'])} {q['unit']}، متاحة في {s['city']}.",
                 f"السعر: {fmt(s['price'])} جنيه لكل {q['unit']}",
                 f"الإجمالي: {fmt(s['price'] * q['value'])} جنيه"]
        if s.get("phone"):
            lines.append(f"للتواصل: {s['phone']}")
        ref = self._verdict_text(m, q, s["condition"], s["price"])
        lines.append("مرجع السعر: " + ref)
        return ["\n".join(lines)]

    def _confirm(self, sess):
        s = sess.slots
        m, q = s["material"], s["quantity"]
        listing = {"material": m["text"], "catalogue_item": m["item"].name if m.get("item") else None,
                   "condition": s["condition"], "quantity": q["value"], "unit": q["unit"],
                   "price_per_unit_egp": s["price"], "total_egp": s["price"] * q["value"],
                   "city": s["city"], "phone": s.get("phone")}
        return self._reset(sess, ["تم تأكيد الإعلان."], action={"type": "create_listing", "listing": listing})

    # ---------------------------------------------------------------- helpers
    def _cancel(self, sess):
        return self._reset(sess, ["تمام، اتلغى."])

    def _reset(self, sess, text, action=None):
        sess.flow = sess.step = None
        sess.slots, sess.options, sess.pending_unit = {}, [], None
        return Reply(text=text, buttons=[], action=action, state="idle")

    def _r(self, sess, text, buttons=None, state=None):
        return Reply(text=text, buttons=buttons or [], state=state or sess.step or "idle")
