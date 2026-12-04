"""Adversarial tests for price_reference.py v3 against the real 2026-11-25 CSVs.
Run: python3 test_price_reference.py  (from the package directory)
"""
import unittest
from barter_bot import price_reference as pr

import pathlib
ROWS = pr.load([str(pathlib.Path(__file__).resolve().parent.parent / "data" / "prices.csv")])
NEW = {"condition": "new"}


class Coverage(unittest.TestCase):
    @unittest.skip("needs the separate 55-row qsmind CSV, which is not part of this 154-row corpus")
    def test_loads_all_rows(self):
        self.assertEqual(len(ROWS), 154 + 55)

    def test_rebar_single_tier(self):
        sel, guide, dropped, reason = pr.reference_range(
            ROWS, "حديد تسليح", "بشاي", "طن", tier="market-list", **NEW)
        self.assertTrue(sel, reason)
        self.assertEqual({r.source for r in sel}, {"borsaegy"})

    @unittest.skip("needs the separate 55-row qsmind CSV, which is not part of this 154-row corpus")
    def test_collected_date_preferred_over_observed(self):
        qsm = [r for r in ROWS if r.source == "qsmind" and r.date_collected]
        self.assertTrue(qsm)
        for r in qsm:
            self.assertNotEqual(str(r.effective_date), "2026-11-25",
                                "QSM effective date must come from collection, not observation")

    @unittest.skip("needs the separate 55-row qsmind CSV, which is not part of this 154-row corpus")
    def test_unit_alias_m3(self):
        sel, _, _, reason = pr.reference_range(
            ROWS, "خرسانة", "sulphate", "متر مكعب", **NEW)
        self.assertTrue(sel, f"m³ alias to متر مكعب failed: {reason}")


class AdversarialInputs(unittest.TestCase):
    def test_nan_price_abstains(self):
        v = pr.check_price(ROWS, "حديد تسليح", "بشاي", "طن", float("nan"),
                           tier="market-list", **NEW)
        self.assertEqual(v.status, "abstain")
        self.assertIn("invalid price", v.reason)

    def test_zero_negative_inf_prices_abstain(self):
        for bad in (0, -5, float("inf"), -float("inf")):
            v = pr.check_price(ROWS, "حديد تسليح", "بشاي", "طن", bad,
                               tier="market-list", **NEW)
            self.assertEqual(v.status, "abstain", f"price {bad} must abstain")

    def test_empty_item_abstains(self):
        v = pr.check_price(ROWS, "حديد تسليح", "", "طن", 40000,
                           tier="market-list", **NEW)
        self.assertEqual(v.status, "abstain")
        self.assertIn("non-empty", v.reason)

    def test_empty_category_abstains(self):
        v = pr.check_price(ROWS, "", "بشاي", "طن", 40000, tier="market-list", **NEW)
        self.assertEqual(v.status, "abstain")

    def test_broad_item_merging_distinct_items_abstains(self):
        # "عز" matches both حديد عز and حديد عز لفائف -> must refuse and count
        sel, _, _, reason = pr.reference_range(ROWS, "حديد تسليح", "عز", "طن",
                                               tier="factory/distributor-guide", **NEW)
        self.assertFalse(sel)
        self.assertIn("2 distinct items", reason)

    def test_spec_resolves_ambiguity(self):
        # spec=لفائف narrows to the coils row only; it is approx -> guide_only
        v = pr.check_price(ROWS, "حديد تسليح", "عز", "طن", 38000,
                           spec="لفائف", tier="factory/distributor-guide", **NEW)
        self.assertEqual(v.status, "guide_only", v.reason)
        self.assertEqual(v.ref_low, 38000.0)


class ConditionGate(unittest.TestCase):
    def test_condition_none_abstains(self):
        v = pr.check_price(ROWS, "حديد تسليح", "بشاي", "طن", 39800,
                           tier="market-list")
        self.assertEqual(v.status, "abstain")
        self.assertIn("condition unspecified", v.reason)

    def test_condition_empty_abstains(self):
        v = pr.check_price(ROWS, "حديد تسليح", "بشاي", "طن", 39800,
                           tier="market-list", condition="  ")
        self.assertEqual(v.status, "abstain")

    def test_condition_used_abstains(self):
        v = pr.check_price(ROWS, "حديد تسليح", "بشاي", "طن", 30000,
                           tier="market-list", condition="used")
        self.assertEqual(v.status, "abstain")

    def test_scrap_rows_not_eligible_under_new(self):
        sel, _, _, reason = pr.reference_range(
            ROWS, "ألومنيوم خردة", "مبشور", "كجم", condition="new")
        self.assertFalse(sel, "scrap rows must be invisible to condition=new")

    def test_scrap_is_guide_only_no_verdict(self):
        v = pr.check_price(ROWS, "ألومنيوم خردة", "مبشور", "كجم", 99999,
                           condition="scrap")
        self.assertEqual(v.status, "guide_only")
        self.assertEqual(v.ref_low, 150.0)
        self.assertNotIn("above_published", v.status)


class SliceGuards(unittest.TestCase):
    def test_mixed_geography_abstains_without_selection(self):
        # خرسانة sulphate only in Greater Cairo; force a mixed-geography slice via rebar
        # rebar market-list is Egypt-unspecified only, so use QSM+news shared item:
        # simplest mixed case: category with both geographies, no geography arg
        sel, _, _, reason = pr.reference_range(
            ROWS, "ألومنيوم", "سلك", "طن", **NEW)  # afaq Egypt-unspecified only
        self.assertTrue(sel, reason)  # single geography -> fine
        # now a genuinely mixed slice: جبس exists as market-list (Egypt-unspecified)
        # and bulk>=30t (Egypt-unspecified) -> tier guard fires; geography guard
        # needs a mixed-geography selection, construct via QSM+news overlap:
        mixed = [r for r in ROWS if r.geography == "Greater Cairo"][:1] + \
                [r for r in ROWS if r.geography == "Egypt-unspecified"][:1]
        # synthetic slice check through module path:
        sel2, _, _, reason2 = pr.reference_range(
            mixed, "جبس" if any("جبس" in r.category for r in mixed) else mixed[0].category,
            mixed[0].item, mixed[0].unit, condition="new")
        if len({r.geography for r in sel0}) if False else None:
            pass
        # direct guard: two rows differing only in geography, same matching keys
        a = pr.Row("فئة", "صنف", "", "طن", 1, 2, "t", "unknown", "x", "stated",
                   "Egypt-unspecified", "new-guide", "2026-11-25", "", "s1", "u1")
        b = pr.Row("فئة", "صنف", "", "طن", 1, 2, "t", "unknown", "x", "stated",
                   "Greater Cairo", "new-guide", "2026-11-25", "", "s2", "u2")
        sel3, _, _, reason3 = pr.reference_range([a, b], "فئة", "صنف", "طن",
                                                 condition="new")
        self.assertFalse(sel3)
        self.assertIn("geography", reason3)

    def test_ambiguous_tier_refused_by_default(self):
        sel, _, _, reason = pr.reference_range(ROWS, "حديد تسليح", "بشاي", "طن", **NEW)
        self.assertFalse(sel)
        self.assertIn("tier unspecified", reason)

    def test_ambiguous_tax_refused_by_default(self):
        # synthetic: same keys, one VAT-included + one unknown -> must refuse
        a = pr.Row("فئة", "صنف", "", "طن", 1, 2, "t", "VAT-included", "x", "stated",
                   "Egypt-unspecified", "new-guide", "2026-11-25", "", "s1", "u1")
        b = pr.Row("فئة", "صنف", "", "طن", 1, 2, "t", "unknown", "x", "stated",
                   "Egypt-unspecified", "new-guide", "2026-11-25", "", "s2", "u2")
        sel, _, _, reason = pr.reference_range([a, b], "فئة", "صنف", "طن",
                                               condition="new")
        self.assertFalse(sel)
        self.assertIn("tax", reason)

    def test_vat_known_unknown_never_mixed(self):
        sel, _, _, reason = pr.reference_range(ROWS, "حديد تسليح", "بشاي", "طن",
                                               tier="market-list", tax="VAT-included",
                                               **NEW)
        self.assertTrue(sel, reason)
        self.assertEqual({r.tax_flag for r in sel}, {"VAT-included"})


class AgeHandling(unittest.TestCase):
    def test_partial_age_params_abstain_both_ways(self):
        v1 = pr.check_price(ROWS, "حديد تسليح", "بشاي", "طن", 39800,
                            tier="market-list", as_of="2026-11-25", **NEW)
        v2 = pr.check_price(ROWS, "حديد تسليح", "بشاي", "طن", 39800,
                            tier="market-list", max_age_days=7, **NEW)
        for v in (v1, v2):
            self.assertEqual(v.status, "abstain")
            self.assertIn("together", v.reason)

    def test_invalid_as_of_abstains_no_crash(self):
        v = pr.check_price(ROWS, "حديد تسليح", "بشاي", "طن", 39800,
                           tier="market-list", as_of="not-a-date", max_age_days=7, **NEW)
        self.assertEqual(v.status, "abstain")
        self.assertIn("invalid as_of", v.reason)

    def test_old_reference_abstains(self):
        v = pr.check_price(ROWS, "حديد تسليح", "بشاي", "طن", 39800,
                           tier="market-list", as_of="2027-03-01", max_age_days=7, **NEW)
        self.assertEqual(v.status, "abstain")
        self.assertIn("age window", v.reason)

    @unittest.skip("needs the separate 55-row qsmind CSV, which is not part of this 154-row corpus")
    def test_qsm_stale_by_collection_date_not_observed(self):
        # QSM sulphate 350 collected 19 Nov: fresh at 25 Nov+7d, dead at +30d
        v_ok = pr.check_price(ROWS, "خرسانة", "sulphate", "m³", 4200,
                              tax="unknown", as_of="2026-11-25", max_age_days=7, **NEW)
        v_dead = pr.check_price(ROWS, "خرسانة", "sulphate", "m³", 4200,
                                tax="unknown", as_of="2026-12-30", max_age_days=7, **NEW)
        self.assertNotEqual(v_ok.status, "abstain", v_ok.reason)
        self.assertEqual(v_dead.status, "abstain")

    def test_future_dated_rows_dropped_and_counted(self):
        a = pr.Row("فئة", "صنف", "", "طن", 100, 100, "t", "unknown", "x", "stated",
                   "Egypt-unspecified", "new-guide", "2027-01-01", "", "s", "u")
        v = pr.check_price([a], "فئة", "صنف", "طن", 100, condition="new",
                           as_of="2026-11-25", max_age_days=30)
        self.assertEqual(v.status, "abstain")
        self.assertEqual(v.n_dropped_age, 1)


class EstimateExclusion(unittest.TestCase):
    def test_estimates_excluded_even_with_stated_present(self):
        stated = pr.Row("دهانات", "GLC 7070 أكريليك", "15 كجم", "العبوة", 751, 1250,
                        "market-list", "unknown", "x", "stated", "Egypt-unspecified",
                        "new-guide", "2026-11-25", "", "borsaegy", "u")
        est = pr.Row("دهانات", "GLC 7070 أكريليك", "15 كجم", "العبوة", 10, 999999,
                     "market-list", "unknown", "x", "estimate", "Egypt-unspecified",
                     "new-guide", "2026-11-25", "", "borsaegy", "u")
        v = pr.check_price([stated, est], "دهانات", "GLC 7070", "العبوة", 1300,
                           condition="new")
        self.assertEqual(v.status, "above_published_range",
                         "estimate row must not stretch the range")
        self.assertEqual(v.ref_high, 1250.0)
        self.assertEqual(v.n_dropped_estimate, 1)

    def test_estimate_only_guide_no_verdict(self):
        v = pr.check_price(ROWS, "دهانات", "GLC 7070", "العبوة", 99999, **NEW)
        self.assertEqual(v.status, "guide_only")
        self.assertIn("no position verdict", v.reason)

    def test_approx_only_guide_no_verdict(self):
        v = pr.check_price(ROWS, "حديد تسليح", "النوبارية", "طن", 99999, **NEW)
        self.assertEqual(v.status, "guide_only")


class NeutralVerdicts(unittest.TestCase):
    def test_positions_and_language(self):
        mk = lambda p: pr.check_price(ROWS, "حديد تسليح", "بشاي", "طن", p,
                                      tier="market-list", **NEW)
        self.assertEqual(mk(39800).status, "within_published_range")
        self.assertEqual(mk(60000).status, "above_published_range")
        self.assertEqual(mk(10000).status, "below_published_range")
        for p in (10000, 39800, 60000):
            v = mk(p)
            low = v.reason.lower()
            self.assertNotIn("overpric", low)
            self.assertNotIn("fair", low)

    def test_verdict_carries_full_provenance(self):
        v = pr.check_price(ROWS, "حديد تسليح", "بشاي", "طن", 39800,
                           tier="market-list", **NEW)
        self.assertEqual(v.sources, ["borsaegy"])
        self.assertEqual(v.tax_used, ["VAT-included"])
        self.assertTrue(any("inferred" in p or "page header" in p
                            for p in v.tax_provenance))


class FinalReviewerFixes(unittest.TestCase):
    def mkrow(self, item, spec, tier="factory/distributor-guide"):
        return pr.Row("حديد تسليح", item, spec, "طن", 37000, 38000, tier, "unknown",
                      "not stated", "stated", "Egypt-unspecified", "new-guide",
                      "2026-11-25", "", "src", "http://example.com/1")

    def test_max_age_string_abstains_no_typeerror(self):
        sel, _, _, reason = pr.reference_range([self.mkrow("حديد عز", "بالمصنع")],
                                               "حديد تسليح", "حديد عز", "طن",
                                               tier="factory/distributor-guide",
                                               condition="new",
                                               as_of="2026-11-25", max_age_days="30")
        self.assertFalse(sel)
        self.assertIn("max_age_days", reason)

    def test_max_age_bool_and_negative_abstain(self):
        for bad in (True, -1):
            sel, _, _, reason = pr.reference_range([self.mkrow("حديد عز", "بالمصنع")],
                                                   "حديد تسليح", "حديد عز", "طن",
                                                   tier="factory/distributor-guide",
                                                   condition="new",
                                                   as_of="2026-11-25", max_age_days=bad)
            self.assertFalse(sel, f"max_age_days={bad!r} accepted")
            self.assertIn("max_age_days", reason)

    def test_exact_item_precedence_single_spec(self):
        rows = [self.mkrow("حديد عز", "بالمصنع"), self.mkrow("حديد عز لفائف", "تقريبي")]
        sel, _, _, reason = pr.reference_range(rows, "حديد تسليح", "حديد عز", "طن",
                                               tier="factory/distributor-guide",
                                               condition="new")
        self.assertTrue(sel, reason)
        self.assertEqual({r.item for r in sel}, {"حديد عز"})

    def test_exact_item_spanning_specs_still_abstains(self):
        rows = [self.mkrow("حديد عز", "بالمصنع"), self.mkrow("حديد عز", "تجزئة"),
                self.mkrow("حديد عز لفائف", "تقريبي")]
        sel, _, _, reason = pr.reference_range(rows, "حديد تسليح", "حديد عز", "طن",
                                               tier="factory/distributor-guide",
                                               condition="new")
        self.assertFalse(sel)
        self.assertIn("spec", reason)

    def test_no_exact_match_ambiguity_gate_unchanged(self):
        rows = [self.mkrow("حديد عز", "بالمصنع"), self.mkrow("حديد عز لفائف", "تقريبي")]
        sel, _, _, reason = pr.reference_range(rows, "حديد تسليح", "عز", "طن",
                                               tier="factory/distributor-guide",
                                               condition="new")
        self.assertFalse(sel)
        self.assertIn("ambiguous", reason)


if __name__ == "__main__":
    unittest.main(verbosity=2)
