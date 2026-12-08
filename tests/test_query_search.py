"""The local /ai/search: request-scoped, and a stated size is respected."""
import json
from pathlib import Path

from fastapi.testclient import TestClient

import integration.api as api
from semantic.query_search import parse_query, row_sizes, search_listings

RECORDED = json.loads((Path(__file__).parent / "fixtures" / "ai_search_recorded.json")
                      .read_text(encoding="utf-8"))

IRON_12 = {"id": "L12", "title": "خردة حديد تسليح 12 مم", "description": "خردة من مصنع",
           "specifications": "diameter: 12 mm", "price": 18500.0, "unit": "طن",
           "availableQuantity": 40.0, "minimumOrderQuantity": 5.0, "condition": "scrap",
           "city": "العاشر من رمضان", "status": "PUBLISHED"}
IRON_16 = {"id": "L16", "title": "حديد تسليح 16 مم جديد", "description": "لفات جديدة",
           "specifications": "diameter: 16 mm", "price": 39500.0, "unit": "طن",
           "availableQuantity": 120.0, "minimumOrderQuantity": 10.0, "condition": "new",
           "city": "القاهرة", "status": "PUBLISHED"}
WOOD = {"id": "W1", "title": "خشب كونتر 18 مم", "description": "لوح خشب",
        "price": 9000.0, "unit": "متر", "availableQuantity": 100.0,
        "minimumOrderQuantity": 10.0, "condition": "new", "city": "القاهرة",
        "status": "PUBLISHED"}


def test_a_stated_size_is_parsed():
    parsed = parse_query("عايز 5 طن حديد تسليح 12 مم")
    assert parsed["size"]["value"] == 12.0
    assert parsed["size"]["unit"] == "mm"
    assert parsed["quantity"] == 5.0
    assert "مم" not in parsed["material"]


def test_sizes_are_read_in_millimetres():
    assert row_sizes(IRON_12) == {12.0}
    assert row_sizes(IRON_16) == {16.0}
    assert row_sizes({"title": "مواسير 2 سم"}) == {20.0}


def test_twelve_mm_never_returns_sixteen_mm_as_exact():
    answer = search_listings("عايز 5 طن حديد تسليح 12 مم", [IRON_12, IRON_16], top_k=5)
    assert answer["exact_listing_ids"] == ["L12"]
    assert answer["alternative_listing_ids"] == ["L16"]
    assert answer["alt_reason"] == "size"
    assert answer["status"] == "MATCH_FOUND"


def test_sixteen_mm_prefers_the_sixteen_mm_row():
    answer = search_listings("محتاج 10 طن حديد تسليح 16 مم", [IRON_12, IRON_16], top_k=5)
    assert answer["exact_listing_ids"] == ["L16"]
    assert "L12" in answer["alternative_listing_ids"]


def test_two_requests_with_disjoint_listings_never_mix():
    first = search_listings("عايز حديد تسليح", [IRON_12, IRON_16], top_k=10)
    second = search_listings("عايز خشب", [WOOD], top_k=10)
    third = search_listings("عايز حديد", [], top_k=10)
    assert set(first["exact_listing_ids"]) <= {"L12", "L16"}
    assert set(second["exact_listing_ids"]) <= {"W1"}
    assert "L12" not in second["exact_listing_ids"]
    assert third["exact_listing_ids"] == [] and third["status"] == "NO_EXACT_MATCH"


def test_no_exact_match_is_the_abstain_path():
    answer = search_listings("عايز 5 طن حديد في أسوان", [IRON_12, IRON_16], top_k=5)
    assert answer["status"] == "NO_EXACT_MATCH"
    assert answer["exact_listing_ids"] == []
    assert answer["alternative_listing_ids"]
    assert answer["alt_reason"] in ("city", "size", "condition")


def test_every_recorded_case_only_returns_ids_from_its_own_payload():
    for case in RECORDED:
        own = {str(row["id"]) for row in case["listings"]}
        answer = search_listings(case["query"], case["listings"], top_k=case["top_k"])
        returned = set(answer["exact_listing_ids"]) | set(answer["alternative_listing_ids"])
        assert returned <= own, (case["case"], returned - own)


def test_another_material_family_is_never_exact():
    copper = {"id": "C1", "title": "خردة نحاس أحمر 99%", "category": "copper",
              "condition": "scrap", "price": 310000.0, "unit": "ton",
              "availableQuantity": 3.0, "minimumOrderQuantity": 1.0, "city": "Cairo"}
    aluminium = {"id": "A1", "title": "ألومنيوم سكراب", "category": "aluminum",
                 "condition": "scrap", "price": 62000.0, "unit": "ton",
                 "availableQuantity": 8.0, "minimumOrderQuantity": 1.0, "city": "Alexandria"}
    answer = search_listings("عايز أشتري نحاس خردة بكميات كبيرة", [copper, aluminium], top_k=5)
    assert answer["exact_listing_ids"] == ["C1"]
    assert answer["alternative_listing_ids"] == ["A1"]
    assert answer["alt_reason"] == "material"


def test_a_family_with_no_listings_abstains():
    answer = search_listings("محتاج بلاستيك PET مجروش للتصدير بكميات كبيرة",
                             [IRON_12, WOOD], top_k=5)
    assert answer["status"] == "NO_EXACT_MATCH"
    assert answer["exact_listing_ids"] == []
    assert answer["alt_reason"] == "material"


def test_the_recorded_cases_match_the_live_answers_where_the_live_answer_was_right():
    copper_case, plastic_case = RECORDED[1], RECORDED[3]
    copper = search_listings(copper_case["query"], copper_case["listings"],
                             top_k=copper_case["top_k"])
    assert copper["exact_listing_ids"] == copper_case["recorded_response"]["exact_listing_ids"]
    plastic = search_listings(plastic_case["query"], plastic_case["listings"],
                              top_k=plastic_case["top_k"])
    assert plastic["status"] == "NO_EXACT_MATCH"
    assert plastic["exact_listing_ids"] == []


def test_the_route_is_request_scoped_end_to_end():
    client = TestClient(api.app)
    first = client.post("/ai/search", json={"query": "عايز حديد تسليح", "top_k": 10,
                                            "listings": [IRON_12, IRON_16]}).json()
    assert set(first["exact_listing_ids"]) <= {"L12", "L16"}
    second = client.post("/ai/search", json={"query": "عايز حديد تسليح", "top_k": 10,
                                             "listings": [WOOD]}).json()
    assert "L12" not in second["exact_listing_ids"] and "L16" not in second["exact_listing_ids"]
    third = client.post("/ai/search", json={"query": "عايز حديد", "top_k": 10,
                                            "listings": []}).json()
    assert third["exact_listing_ids"] == [] and third["results"] == []


def test_the_route_answers_the_recorded_twelve_mm_case_correctly():
    case = RECORDED[0]
    answer = TestClient(api.app).post("/ai/search", json={
        "query": case["query"], "top_k": case["top_k"], "listings": case["listings"]}).json()
    assert answer["exact_listing_ids"][0] == "lst_1001"
    assert "lst_1002" not in answer["exact_listing_ids"]
    assert "lst_1002" in answer["alternative_listing_ids"]
    assert answer["alt_reason"] == "size"


def test_the_route_rejects_bad_input():
    client = TestClient(api.app)
    assert client.post("/ai/search", json={"query": ""}).status_code == 422
    assert client.post("/ai/search", json={"query": "حديد", "top_k": 500}).status_code == 422
    assert client.post("/ai/search", json={"query": "حديد", "nope": 1}).status_code == 422
