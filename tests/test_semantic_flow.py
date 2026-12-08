"""End to end: the buyer's reply, the AI service, and their listing API over real HTTP."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

import pytest

from chatbot.barter_bot.composer import Composer
from chatbot.barter_bot.listings_client import ListingsClient
from chatbot.barter_bot.service import Engine
from semantic.service import ListingSearchService
from tests.fake_semantic import FakeEmbedder, row

SOURCE = {"a1": {"id": "a1", "title": "خردة حديد تسليح 12 مم", "description": "خردة من مصنع",
                 "type": "fixed", "status": "PUBLISHED", "salesMethod": "FIXED_PRICE",
                 "price": 18500, "unit": "طن", "availableQuantity": 40,
                 "minimumOrderQuantity": 5, "condition": "scrap",
                 "governorate": "الشرقية", "city": "العاشر من رمضان",
                 "category": {"id": "c1", "name": "حديد تسليح"},
                 "company": {"id": "co1", "name": "النور للمعادن", "verificationStatus": "VERIFIED"},
                 "images": [], "publishedAt": "2026-12-01T09:30:00.000Z"}}


class Handler(BaseHTTPRequestHandler):
    service = None

    def _json(self, status, payload):
        body = json.dumps(payload, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):                                   # noqa: N802
        parts = urlsplit(self.path)
        if parts.path.rstrip("/") == "/api/listings":
            return self._json(200, {"success": True, "message": "ok",
                                    "data": list(SOURCE.values())})
        listing_id = parts.path.rstrip("/").split("/")[-1]
        if listing_id in SOURCE:
            return self._json(200, {"success": True, "data": SOURCE[listing_id]})
        return self._json(404, {"success": False, "message": "Listing not found"})

    def do_POST(self):                                  # noqa: N802
        length = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(length) or b"{}")
        if self.path.rstrip("/") == "/ai/listing-search":
            out = self.service.search(body.get("query", ""), body.get("filters"),
                                      body.get("top_k"))
            return self._json(200, out)
        return self._json(404, {"detail": "not found"})

    def log_message(self, *args):
        pass


@pytest.fixture()
def server(tmp_path):
    Handler.service = ListingSearchService(
        source=__import__("semantic.source", fromlist=["ListingSource"]).ListingSource(
            "http://placeholder"),
        embedder=FakeEmbedder(), index_dir=tmp_path, lazy_minutes=10 ** 9, refresh_top=5)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    Handler.service.source.base_url = base
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    Handler.service.refresh(full=True)
    yield base, httpd
    httpd.shutdown()


def reply_for(search, text="محتاج 5 طن حديد خردة من العاشر من رمضان"):
    engine = Engine(search=search, composer=Composer(transport=None))
    out = engine.handle_message("test", text)
    return "\n".join(out["replies"])


def test_a_price_raised_in_the_source_reaches_the_reply_with_an_old_index(server):
    base, _ = server
    client = ListingsClient(base, semantic_url=base)
    SOURCE["a1"]["price"] = 19900                       # seller changed the price after indexing
    reply = reply_for(client.search)
    assert "19900" in reply
    assert "18500" not in reply


def test_a_listing_removed_after_indexing_is_not_offered(server):
    base, _ = server
    client = ListingsClient(base, semantic_url=base)
    SOURCE.pop("a1")
    reply = reply_for(client.search)
    assert "خردة حديد تسليح" not in reply
    assert "18500" not in reply
    SOURCE["a1"] = {"id": "a1", "title": "خردة حديد تسليح 12 مم", "description": "خردة من مصنع",
                    "type": "fixed", "status": "PUBLISHED", "salesMethod": "FIXED_PRICE",
                    "price": 18500, "unit": "طن", "availableQuantity": 40,
                    "minimumOrderQuantity": 5, "condition": "scrap",
                    "governorate": "الشرقية", "city": "العاشر من رمضان",
                    "category": {"id": "c1", "name": "حديد تسليح"},
                    "company": {"id": "co1", "name": "النور للمعادن",
                                "verificationStatus": "VERIFIED"},
                    "images": [], "publishedAt": "2026-12-01T09:30:00.000Z"}


def test_the_ai_service_being_down_changes_nothing_for_the_buyer(server):
    base, _ = server
    with_semantic = reply_for(ListingsClient(base, semantic_url="http://127.0.0.1:9").search)
    without = reply_for(ListingsClient(base).search)
    assert with_semantic == without
    assert "19900" not in with_semantic and "18500" in with_semantic
    for wording in ("مش قادر", "خطأ", "error", "timeout", "AI"):
        assert wording not in with_semantic
