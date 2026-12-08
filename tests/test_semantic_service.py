"""The search service: index, delta refresh, filters, and prices kept current by id."""
from semantic.service import ListingSearchService, comparable
from tests.fake_semantic import FakeEmbedder, FakeSource, row

ROWS = [
    row("a1", "خردة حديد تسليح", 18500.0),
    row("a2", "حديد تسليح جديد", 39500.0, condition="new", city="القاهرة"),
    row("a9", "نحاس أحمر خردة", 90000.0, available=2.0, minimum=1.0),
]


def service(tmp_path, rows=None, **kwargs):
    source = FakeSource(rows if rows is not None else ROWS)
    options = dict(delta_minutes=10, lazy_minutes=15, refresh_top=5)
    options.update(kwargs)
    return ListingSearchService(source=source, embedder=FakeEmbedder(),
                                index_dir=tmp_path, **options)


def test_full_refresh_indexes_every_listing(tmp_path):
    svc = service(tmp_path)
    stats = svc.refresh(full=True)
    assert stats["count"] == 3
    assert svc.index.ids == ["a1", "a2", "a9"]
    assert svc.index.meta["count"] == 3


def test_second_refresh_embeds_nothing_when_the_source_is_unchanged(tmp_path):
    svc = service(tmp_path)
    svc.refresh(full=True)
    assert svc.refresh()["embedded"] == 0


def test_delta_embeds_only_the_new_listing(tmp_path):
    svc = service(tmp_path)
    svc.refresh(full=True)
    svc.source.rows["a10"] = row("a10", "ألومنيوم سكراب", 50000.0)
    stats = svc.refresh()
    assert stats["embedded"] == 1
    assert "a10" in svc.index.ids


def test_a_listing_that_left_the_source_is_dropped(tmp_path):
    svc = service(tmp_path)
    svc.refresh(full=True)
    svc.source.rows.pop("a9")
    stats = svc.refresh()
    assert stats["dropped"] == 1
    assert "a9" not in svc.index.ids


def test_search_ranks_the_matching_material_first(tmp_path):
    svc = service(tmp_path)
    svc.refresh(full=True)
    out = svc.search("خردة حديد", {"city": "العاشر من رمضان"})
    assert out["count"] >= 1
    assert out["results"][0]["id"] in ("a1", "a9")
    assert "score" in out["results"][0]


def test_filters_apply_around_the_ranking(tmp_path):
    svc = service(tmp_path)
    svc.refresh(full=True)
    out = svc.search("حديد", {"condition": "new"})
    assert [r["id"] for r in out["results"]] == ["a2"]
    assert svc.search("حديد", {"max_price": 20000})["results"][0]["id"] == "a1"


def test_quantity_filter_compares_within_mass_units_only(tmp_path):
    rows = ROWS + [row("a11", "خردة حديد بالكيلو", 18.5, available=40.0, minimum=0.05)]
    svc = service(tmp_path, rows)
    svc.refresh(full=True)
    # 100 kg is 0.1 ton: it fits a row whose minimum order is 0.05 ton...
    out = svc.search("خردة حديد", {"min_quantity": 100.0, "unit": "كجم"})
    assert "a11" in [r["id"] for r in out["results"]]
    # ...but not one whose minimum order is 5 tons, even though 100 kg is a small number.
    assert "a1" not in [r["id"] for r in out["results"]]
    # 6 tons fits a1 and is not a small number any more.
    out = svc.search("خردة حديد", {"min_quantity": 6.0, "unit": "طن"})
    assert "a1" in [r["id"] for r in out["results"]]
    # 500 tons does not fit anything.
    out = svc.search("خردة حديد", {"min_quantity": 500.0, "unit": "طن"})
    assert out["results"] == []
    assert comparable(1.0, "طن", "كجم") == 1000.0
    assert comparable(1.0, "طن", "لوح") is None


def test_price_changed_in_the_source_is_returned_even_when_the_index_is_old(tmp_path):
    """The by-id re-read is what makes a stale index acceptable."""
    svc = service(tmp_path, lazy_minutes=10 ** 9)      # never auto-refresh during this test
    svc.refresh(full=True)
    assert svc.index.rows[0]["price"] == 18500.0
    svc.source.rows["a1"] = row("a1", "خردة حديد تسليح", 19900.0)   # seller raised the price
    out = svc.search("خردة حديد", {"city": "العاشر من رمضان"}, top_k=1)
    assert out["results"][0]["id"] == "a1"
    assert out["results"][0]["price"] == 19900.0
    assert svc.index.rows[0]["price"] == 19900.0        # the index learned the new price
    assert out["refreshed"] >= 1


def test_a_listing_sold_since_the_index_was_built_is_not_offered(tmp_path):
    svc = service(tmp_path, lazy_minutes=10 ** 9)
    svc.refresh(full=True)
    svc.source.rows.pop("a1")
    out = svc.search("خردة حديد", {"city": "العاشر من رمضان"})
    assert "a1" not in [r["id"] for r in out["results"]]
    assert "a1" not in svc.index.ids


def test_a_stale_index_refreshes_itself_on_the_next_search(tmp_path):
    svc = service(tmp_path, lazy_minutes=15)
    svc.refresh(full=True)
    svc._index.meta["built_at_ts"] -= 60 * 60           # an hour old
    svc.source.rows["a10"] = row("a10", "ألومنيوم سكراب", 50000.0)
    svc.search("ألومنيوم")
    assert "a10" in svc.index.ids
