import os, glob, unittest
from barter_bot import price_reference as pr
from barter_bot import listing_check as lc

HERE = os.path.dirname(os.path.abspath(__file__))
ROWS = pr.load([os.path.join(os.path.dirname(HERE), "data", "prices.csv")])


def mk(item, spec, price=(37000, 38000), cond="new-guide", prec="stated", tier="factory/distributor-guide",
       tax="unknown", geo="Egypt-unspecified"):
    return pr.Row("حديد تسليح", item, spec, "طن", price[0], price[1], tier, tax, "not stated",
                  prec, geo, cond, "2026-11-25", "", "s", "http://example.com/1")


BASE = dict(category="حديد تسليح", item="حديد عز", unit="طن", price=37500, condition="new")


class Contract(unittest.TestCase):
    def test_non_dict_and_unknown_fields(self):
        self.assertEqual(lc.check_listing(ROWS, "x")["status"], "abstain")
        r = lc.check_listing(ROWS, dict(BASE, seller_phone="1"))
        self.assertEqual(r["status"], "abstain"); self.assertIn("unsupported", r["reason"])

    def test_missing_required_each(self):
        for k in lc.REQUIRED:
            d = dict(BASE); d.pop(k)
            r = lc.check_listing(ROWS, d)
            self.assertEqual(r["status"], "abstain", k); self.assertIsNone(r["display"])

    def test_non_text_fields(self):
        for k in ("category", "item", "unit", "condition"):
            self.assertEqual(lc.check_listing(ROWS, dict(BASE, **{k: 5}))["status"], "abstain")

    def test_bad_prices(self):
        for p in ("100", True, 0, -5, float("nan"), float("inf")):
            self.assertEqual(lc.check_listing(ROWS, dict(BASE, price=p))["status"], "abstain", p)

    def test_unsupported_condition_abstains(self):
        for c in ("used", "مستعمل", "unknown", " ", "refurbished"):
            self.assertEqual(lc.check_listing(ROWS, dict(BASE, condition=c))["status"], "abstain", c)

    def test_unsupported_material_unit(self):
        self.assertEqual(lc.check_listing(ROWS, dict(BASE, category="سيراميك"))["status"], "abstain")
        r = lc.check_listing(ROWS, dict(BASE, unit="كيس"))
        self.assertEqual(r["status"], "abstain")

    def test_abstain_never_carries_range(self):
        r = lc.check_listing(ROWS, dict(BASE, condition="used"))
        self.assertEqual(set(r), {"status", "reason", "display"}); self.assertIsNone(r["display"])

    def test_bad_optional_params_abstain(self):
        rows = [mk("حديد عز", "بالمصنع")]
        for kw in (dict(max_age_days="30", as_of="2026-11-25"), dict(as_of="2026-11-25"),
                   dict(as_of="garbage", max_age_days=30)):
            self.assertEqual(lc.check_listing(rows, dict(BASE, **kw))["status"], "abstain", kw)


class DisplayAlwaysCarriesTreatment(unittest.TestCase):
    NEEDLES = ("tier:", "tax:", "geography:", "transport:", "source dates:", "not a transaction price")

    def test_verdict_display_complete(self):
        rows = [mk("حديد عز", "سعر الموزع تسليم أرض المصنع")]
        r = lc.check_listing(rows, BASE)
        self.assertEqual(r["status"], "within_published_range")
        for n in self.NEEDLES:
            self.assertIn(n, r["display"])
        self.assertIn("ex-factory (transport excluded)", r["display"])
        self.assertIn("37000", r["display"])

    def test_transport_not_stated_is_said(self):
        r = lc.check_listing([mk("حديد عز", "قطر 10")], BASE)
        self.assertIn("transport treatment not stated", r["display"])

    def test_guide_only_display_flagged(self):
        r = lc.check_listing([mk("حديد عز", "تقريبي", prec="approx")], BASE)
        self.assertEqual(r["status"], "guide_only")
        for n in self.NEEDLES:
            self.assertIn(n, r["display"])
        self.assertIn("GUIDE ONLY", r["display"])

    def test_scrap_guide_only(self):
        r = lc.check_listing([mk("حديد عز", "خردة", cond="scrap")], dict(BASE, condition="scrap"))
        self.assertEqual(r["status"], "guide_only"); self.assertIn("GUIDE ONLY", r["display"])

    def test_every_nonabstain_over_real_corpus_has_treatment(self):
        n = 0
        for row in ROWS:
            r = lc.check_listing(ROWS, dict(category=row.category, item=row.item, unit=row.unit,
                                            price=(row.low + row.high) / 2, condition="new",
                                            spec=row.spec, tier=row.tier, tax=row.tax_flag,
                                            geography=row.geography))
            if r["status"] != "abstain":
                n += 1
                for needle in self.NEEDLES:
                    self.assertIn(needle, r["display"], row.item)
            else:
                self.assertIsNone(r["display"])
        self.assertGreater(n, 0)

    def test_neutral_language(self):
        rows = [mk("حديد عز", "بالمصنع")]
        for p in (10, 37500, 99999):
            d = lc.check_listing(rows, dict(BASE, price=p))["display"].lower()
            for bad in ("overpriced", "underpriced", "fair price", "good deal", "scam"):
                self.assertNotIn(bad, d)


if __name__ == "__main__":
    unittest.main(verbosity=1)
