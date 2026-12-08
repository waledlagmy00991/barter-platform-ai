"""Tests for the listings adapter against the payload bikia-mern actually serves. Offline."""
import json
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from chatbot.barter_bot.listings_client import (
    STATUS_BAD_RESPONSE,
    STATUS_EMPTY,
    STATUS_OK,
    STATUS_UNAVAILABLE,
    STATUS_UNKNOWN_MATERIAL,
    ListingsClient,
)

STATE = {"code": 200, "body": b"{}", "requests": []}


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):                                    # noqa: N802
        STATE["requests"].append(self.path)
        self.send_response(STATE["code"])
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(STATE["body"])

    def log_message(self, *args):
        pass


@pytest.fixture()
def stub():
    STATE.update({"code": 200, "body": b"{}", "requests": []})
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


# Shaped like one row of getMarketplaceListingsService on bikia-mern.
ROW = {
    "id": "5f0f1a8e-0000-4000-8000-000000000001",
    "title": "خردة حديد تسليح 12 مم",
    "description": "خردة حديد من مصنع في العاشر من رمضان، متاحة للتحميل الفوري.",
    "type": "fixed",
    "status": "PUBLISHED",
    "salesMethod": "FIXED_PRICE",
    "price": 18500,
    "unit": "طن",
    "availableQuantity": 40,
    "minimumOrderQuantity": 5,
    "condition": "scrap",
    "governorate": "الشرقية",
    "city": "العاشر من رمضان",
    "publishedAt": "2026-12-01T09:30:00.000Z",
    "category": {"id": "cat-1", "name": "حديد تسليح", "eligibility": "ALLOWED", "isActive": True},
    "company": {"id": "co-1", "name": "شركة النور للمعادن", "verificationStatus": "VERIFIED"},
    "images": ["https://cdn.example.com/a.jpg"],
    "media": [{"id": "m1", "url": "https://cdn.example.com/a.jpg", "type": "IMAGE", "displayOrder": 0}],
}


def reply(rows, code=200):
    STATE["code"] = code
    STATE["body"] = json.dumps({"success": True, "message": "Listings fetched successfully",
                                "data": rows}).encode()


def action(**kw):
    base = {"type": "search_listings", "material": "حديد خردة",
            "catalogue_item": None, "city": "العاشر من رمضان",
            "quantity": {"value": 10.0, "unit": "طن", "raw_unit": "طن"}}
    base.update(kw)
    return base


def test_search_reads_the_real_payload(stub):
    reply([ROW])
    res = ListingsClient(stub).search(action())

    assert res.status == STATUS_OK
    item = res.listings[0]
    assert item.title == "خردة حديد تسليح 12 مم"
    assert item.price == 18500.0
    assert item.unit == "طن"
    assert item.quantity_available == 40.0
    assert item.min_order == 5.0
    assert item.category == "حديد تسليح"
    assert item.company == "شركة النور للمعادن"
    assert item.company_verified is True
    assert item.image_url == "https://cdn.example.com/a.jpg"     # from images[]
    assert item.type == "fixed"                                   # served lower-cased
    assert item.city == "العاشر من رمضان"

    query = urllib.parse.parse_qs(urllib.parse.urlsplit(STATE["requests"][0]).query)
    assert query["q"] == ["حديد خردة"]
    assert query["city"] == ["العاشر من رمضان"]
    assert query["sort"] == ["newest"]


def test_condition_and_budget_are_sent_as_their_params(stub):
    reply([ROW])
    ListingsClient(stub).search(action(condition="scrap", max_price=20000))
    query = urllib.parse.parse_qs(urllib.parse.urlsplit(STATE["requests"][0]).query)
    assert query["condition"] == ["scrap"]
    assert query["maxPrice"] == ["20000"]


def test_no_pagination_param_is_sent(stub):
    reply([ROW])
    ListingsClient(stub).search(action())
    query = urllib.parse.parse_qs(urllib.parse.urlsplit(STATE["requests"][0]).query)
    assert "limit" not in query and "offset" not in query


def test_abstains_without_material_and_never_calls_the_api(stub):
    res = ListingsClient(stub).search(action(material="", catalogue_item=None))
    assert res.status == STATUS_UNKNOWN_MATERIAL
    assert STATE["requests"] == []


def test_abstains_on_another_action_type(stub):
    res = ListingsClient(stub).search({"type": "create_listing", "material": "حديد"})
    assert res.status == STATUS_UNKNOWN_MATERIAL
    assert STATE["requests"] == []


def test_empty_result_is_not_an_error(stub):
    reply([])
    res = ListingsClient(stub).search(action())
    assert res.status == STATUS_EMPTY
    assert res.listings == []


def test_listing_below_the_asked_quantity_is_dropped(stub):
    reply([ROW, dict(ROW, id="2", availableQuantity=4)])
    res = ListingsClient(stub).search(action(quantity={"value": 10.0, "unit": "طن"}))
    assert res.status == STATUS_OK
    assert [l.id for l in res.listings] == [ROW["id"]]
    assert res.filtered_out == 1


def test_minimum_order_above_the_asked_quantity_is_dropped(stub):
    reply([ROW, dict(ROW, id="2", minimumOrderQuantity=25)])
    res = ListingsClient(stub).search(action(quantity={"value": 10.0, "unit": "طن"}))
    assert [l.id for l in res.listings] == [ROW["id"]]
    assert res.filtered_out == 1


def test_everything_filtered_out_is_reported_as_empty(stub):
    reply([dict(ROW, availableQuantity=4)])
    res = ListingsClient(stub).search(action(quantity={"value": 10.0, "unit": "طن"}))
    assert res.status == STATUS_EMPTY
    assert res.filtered_out == 1


def test_scan_is_capped(stub):
    reply([dict(ROW, id=str(i)) for i in range(50)])
    res = ListingsClient(stub, limit=5, max_scan=10).search(action())
    assert len(res.listings) == 5
    assert res.status == STATUS_OK


def test_kilos_are_compared_in_the_listing_unit(stub):
    reply([dict(ROW, availableQuantity=0.05)])          # 50 kg available, 100 kg asked
    res = ListingsClient(stub).search(action(quantity={"value": 100.0, "unit": "كجم"}))
    assert res.status == STATUS_EMPTY
    assert res.filtered_out == 1


def test_incompatible_units_are_never_compared(stub):
    reply([dict(ROW, unit="لوح", availableQuantity=3)])
    res = ListingsClient(stub).search(action(quantity={"value": 100.0, "unit": "كجم"}))
    assert res.status == STATUS_OK                      # kept, not silently dropped
    assert res.listings[0].unit_mismatch is True


def test_unit_mismatch_is_flagged_not_hidden(stub):
    reply([dict(ROW, unit="كيلو", availableQuantity=40000)])
    res = ListingsClient(stub).search(action(quantity={"value": 10.0, "unit": "طن"}))
    assert res.listings[0].unit_mismatch is True


def test_unauthorized_is_unavailable_not_empty(stub):
    reply([], code=401)
    res = ListingsClient(stub, token="t").search(action())
    assert res.status == STATUS_UNAVAILABLE
    assert "401" in res.detail


def test_server_error_is_unavailable(stub):
    reply([], code=503)
    res = ListingsClient(stub).search(action())
    assert res.status == STATUS_UNAVAILABLE
    assert "503" in res.detail


def test_non_json_body_is_bad_response(stub):
    STATE["code"] = 200
    STATE["body"] = b"<html>gateway</html>"
    res = ListingsClient(stub).search(action())
    assert res.status == STATUS_BAD_RESPONSE


def test_unknown_shape_is_bad_response(stub):
    STATE["code"] = 200
    STATE["body"] = json.dumps({"success": True, "message": "ok"}).encode()
    res = ListingsClient(stub).search(action())
    assert res.status == STATUS_BAD_RESPONSE


def test_bare_list_is_accepted(stub):
    STATE["code"] = 200
    STATE["body"] = json.dumps([ROW]).encode()
    res = ListingsClient(stub).search(action())
    assert res.status == STATUS_OK


def test_dead_server_is_unavailable():
    res = ListingsClient("http://127.0.0.1:9", timeout=1.0).search(action())
    assert res.status == STATUS_UNAVAILABLE


def test_result_is_json_serializable(stub):
    reply([ROW])
    payload = json.dumps(ListingsClient(stub).search(action()).to_dict())
    assert json.loads(payload)["listings"][0]["title"].startswith("خردة")
