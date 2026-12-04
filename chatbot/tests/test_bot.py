import json
import pathlib
import threading
import unittest
import urllib.request
from http.server import ThreadingHTTPServer

from barter_bot import entities as E
from barter_bot.intent import IntentClassifier
from barter_bot.retrieval import PriceRetriever
from barter_bot.service import Engine, make_handler
from barter_bot.textnorm import normalize

R = pathlib.Path(__file__).resolve().parent.parent
RET = PriceRetriever(R / "data" / "prices.csv")
CLF = IntentClassifier.load(R / "barter_bot" / "intent_model.json")


class TextAndEntities(unittest.TestCase):
    def test_normalize(self):
        self.assertEqual(normalize("إسمنت  السُّويس!"), "اسمنت السويس")
        self.assertEqual(normalize("٣٧٬٤٦٠"), "37460")

    def test_quantity_price_condition(self):
        t = "عايز ابيع 10 طن حديد عز بسعر 37000 جنيه جديد"
        self.assertEqual(E.extract_quantity(t)["value"], 10.0)
        self.assertEqual(E.extract_price(t), 37000.0)
        self.assertEqual(E.extract_condition(t), "new")

    def test_quantity_is_not_price(self):
        self.assertIsNone(E.extract_price("عايز 10 طن حديد"))

    def test_phone(self):
        self.assertEqual(E.extract_phone("رقمي 01012345678"), "01012345678")
        self.assertIsNone(E.extract_phone("12345"))

    def test_city_brand_clash(self):
        self.assertIsNone(E.extract_city("اسمنت السويس", bare_ok=False))
        self.assertEqual(E.extract_city("في السويس", bare_ok=False), "السويس")
        self.assertEqual(E.extract_city("الاسكندرية"), "الاسكندريه")


class Retrieval(unittest.TestCase):
    def test_exact_item(self):
        r = RET.resolve("حديد عز")
        self.assertEqual((r.status, r.item.name, r.unit), ("answer", "حديد عز", "طن"))

    def test_generic_category_asks(self):
        r = RET.resolve("حديد")
        self.assertEqual(r.status, "clarify")
        self.assertGreater(len(r.options), 1)

    def test_unknown_item_abstains(self):
        for q in ("رخام", "ماسورة بي في سي", "بلاط ارضيات", "خشب موسكي"):
            self.assertEqual(RET.resolve(q).status, "abstain", q)

    def test_wrong_unit_abstains(self):
        r = RET.resolve("رمل ناعم", "طن")
        self.assertEqual(r.status, "abstain")
        self.assertIn("متر مكعب", r.reason)

    def test_bare_metre_resolves_from_item(self):
        self.assertEqual(RET.resolve("رمل ناعم", "متر؟").unit, "متر مكعب")
        self.assertEqual(RET.resolve("حديد عز", "متر؟").status, "abstain")

    def test_tax_slices_never_merge(self):
        from barter_bot.retrieval import published_slices
        r = RET.resolve("حديد عز")
        slices = published_slices(r.item, r.unit)
        self.assertGreater(len(slices), 1)
        self.assertEqual(len({(s["tax"], s["tier"]) for s in slices}), len(slices))

    def test_estimate_rows_excluded(self):
        from barter_bot.retrieval import published_slices
        for it in RET.items:
            for u, rows in it.units.items():
                n_stated = sum(1 for r in rows if r.precision not in ("approx", "estimate"))
                self.assertEqual(sum(s["n"] for s in published_slices(it, u)), n_stated)


class Intent(unittest.TestCase):
    def test_heldout_accuracy_floor(self):
        te = [json.loads(l) for l in open(R / "data" / "intents_test.jsonl", encoding="utf-8")]
        acc = sum(CLF.predict(r["text"])[0] == r["intent"] for r in te) / len(te)
        self.assertGreaterEqual(acc, 0.85)

    def test_probabilities_sum_to_one(self):
        self.assertAlmostEqual(sum(CLF.predict_proba("سعر حديد عز كام").values()), 1.0, places=6)

    def test_test_templates_not_in_train(self):
        tr = {json.loads(l)["text"] for l in open(R / "data" / "intents_train.jsonl", encoding="utf-8")}
        te = {json.loads(l)["text"] for l in open(R / "data" / "intents_test.jsonl", encoding="utf-8")}
        self.assertFalse(tr & te)


class Dialogue(unittest.TestCase):
    def setUp(self):
        self.e = Engine()

    def say(self, sid, *msgs):
        out = None
        for m in msgs:
            out = self.e.handle_message(sid, m)
        return out

    def test_listing_flow_one_question_at_a_time(self):
        e = self.e
        r = e.handle_message("a", "عايز ابيع 10 طن حديد عز")
        self.assertEqual(r["replies"], ["الحالة إيه؟"])
        self.assertEqual(e.handle_message("a", "جديد")["replies"], ["سعرك كام للـطن؟"])
        self.assertEqual(e.handle_message("a", "38000")["replies"], ["الخامة موجودة في أنهي مدينة؟"])
        r = e.handle_message("a", "القاهرة")
        self.assertIn("تليفون", r["replies"][0])
        r = e.handle_message("a", "تخطي")
        self.assertIn("ملخص الإعلان", r["replies"][0])
        self.assertEqual([b["id"] for b in r["buttons"]], ["confirm:", "edit:", "cancel:"])
        r = e.handle_message("a", "", "confirm:")
        self.assertEqual(r["action"]["type"], "create_listing")
        self.assertEqual(r["action"]["listing"]["total_egp"], 380000.0)
        self.assertNotIn("مسودة", " ".join(r["replies"]))

    def test_invalid_phone_reasks(self):
        self.say("b", "عايز ابيع 10 طن حديد عز", "جديد", "38000", "القاهرة")
        r = self.e.handle_message("b", "123")
        self.assertIn("مش مظبوط", r["replies"][0])

    def test_edit_price(self):
        self.say("c", "عايز ابيع 10 طن حديد عز", "جديد", "38000", "القاهرة", "تخطي")
        r = self.e.handle_message("c", "", "edit:")
        self.assertEqual(r["state"], "edit_which")
        r = self.e.handle_message("c", "", "edit:price")
        self.assertIn("سعرك", r["replies"][0])
        r = self.e.handle_message("c", "39000")
        self.assertIn("39,000", r["replies"][0])

    def test_cancel_midflow(self):
        self.say("d", "عايز ابيع 10 طن حديد عز")
        r = self.e.handle_message("d", "الغي")
        self.assertEqual(r["state"], "idle")
        self.assertEqual(r["replies"], ["تمام، اتلغى."])

    def test_unknown_item_never_gets_a_price(self):
        r = self.e.handle_message("e", "سعر الرخام كام")
        self.assertIsNone(r["action"])
        self.assertIn("مش موجود", r["replies"][0])

    def test_price_lookup_returns_reference_action(self):
        r = self.e.handle_message("f", "سعر رمل ناعم كام")
        self.assertEqual(r["action"]["type"], "price_reference")
        self.assertEqual(r["action"]["slices"][0]["low"], 670.0)

    def test_used_condition_is_not_compared(self):
        r = self.say("g", "عايز اقارن سعري", "حديد عز", "5 طن", "مستعمل", "30000")
        self.assertIn("مفيش مرجع منشور للمستعمل", r["replies"][0])

    def test_no_fair_or_overpriced_wording(self):
        r = self.say("h", "عايز اقارن سعري", "حديد عز", "5 طن", "جديد", "90000")
        txt = " ".join(r["replies"])
        for w in ("عادل", "مبالغ", "غالي"):
            self.assertNotIn(w, txt)

    def test_barter(self):
        r = self.e.handle_message("i", "عايز ابدل 20 طن رمل ناعم ب زلط سن")
        self.assertEqual(r["action"]["give"], "رمل ناعم")
        self.assertEqual(r["action"]["want"], "زلط سن")

    def test_sessions_isolated(self):
        self.e.handle_message("s1", "عايز ابيع 10 طن حديد عز")
        r = self.e.handle_message("s2", "اهلا")
        self.assertEqual(r["intent"], "greeting")

    def test_bad_input(self):
        with self.assertRaises(ValueError):
            self.e.handle_message("", "x")
        with self.assertRaises(ValueError):
            self.e.handle_message("x" * 500, "x")
        r = self.e.handle_message("j", "ا" * 5000)
        self.assertIsInstance(r["replies"], list)


class Http(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(Engine()))
        cls.port = cls.srv.server_address[1]
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()

    def post(self, body, raw=None):
        data = raw if raw is not None else json.dumps(body).encode()
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}/message", data=data,
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    def test_health_and_message(self):
        with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health") as r:
            self.assertEqual(json.loads(r.read()), {"status": "ok"})
        code, out = self.post({"session_id": "h1", "text": "اهلا"})
        self.assertEqual(code, 200)
        self.assertEqual(out["intent"], "greeting")

    def test_rejects_bad_requests(self):
        self.assertEqual(self.post(None, raw=b"not json")[0], 400)
        self.assertEqual(self.post({"text": "x"})[0], 400)
        self.assertEqual(self.post(None, raw=b"[1,2]")[0], 400)
        self.assertEqual(self.post(None, raw=b"x" * 9000)[0], 413)


class EvalGates(unittest.TestCase):
    def test_retrieval_heldout(self):
        ev = json.load(open(R / "data" / "retrieval_eval.json", encoding="utf-8"))
        bad = 0
        n = 0
        for q, unit, exp, names in ev["test"]:
            r = RET.resolve(q, unit)
            n += 1
            bad += not (r.status == exp and (exp != "answer" or r.item.name in names))
        self.assertLessEqual(bad / n, 0.05)


if __name__ == "__main__":
    unittest.main()
