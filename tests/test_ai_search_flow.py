"""End to end with no backend: their API fixture, a stub AI service, the real bot flow."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest

from chatbot.barter_bot.composer import Composer
from chatbot.barter_bot.listings_client import ListingsClient
from chatbot.barter_bot.service import Engine

FIXTURE = json.loads((Path(__file__).parent / "fixtures" / "bikia_listings.json")
                     .read_text(encoding="utf-8"))
ROWS = FIXTURE["data"]
IRON = ROWS[0]["id"]
NEW_IRON = ROWS[1]["id"]
ALUMINIUM = ROWS[2]["id"]
COPPER = ROWS[3]["id"]

IRON_Q = "عايز 5 طن خردة حديد تسليح"
NEW_Q = "محتاج 10 طن حديد تسليح 16 مم جديد"
COPPER_Q = "عندك 2 طن نحاس أحمر"
ABSTAIN = "عايز 5 طن خردة حديد في أسوان"

ANSWERS = {
    IRON_Q: {"status": "ok", "exact_listing_ids": [IRON],
             "alternative_listing_ids": [], "resolved_by": "semantic"},
    NEW_Q: {"status": "ok", "exact_listing_ids": [NEW_IRON],
            "alternative_listing_ids": [IRON], "resolved_by": "semantic"},
    COPPER_Q: {"status": "ok", "exact_listing_ids": [COPPER],
               "alternative_listing_ids": [], "resolved_by": "semantic"},
    ABSTAIN: {"status": "no_match", "exact_listing_ids": [],
              "alternative_listing_ids": [], "resolved_by": "semantic"},
}


class Stub(BaseHTTPRequestHandler):
    fail_ai = False
    seen = []

    def _json(self, status, payload):
        body = json.dumps(payload, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):                                   # noqa: N802
        parts = urlsplit(self.path)
        if parts.path.rstrip("/") == "/api/listings":
            query = {k: v[0] for k, v in parse_qs(parts.query).items()}
            rows = [r for r in ROWS if r["status"] == "PUBLISHED"]
            if query.get("q"):
                rows = [r for r in rows if query["q"] in r["title"]]
            return self._json(200, {"success": True, "message": "ok", "data": rows})
        return self._json(404, {"success": False})

    def do_POST(self):                                  # noqa: N802
        length = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(length) or b"{}")
        if self.path.rstrip("/") != "/ai/search":
            return self._json(404, {"detail": "not found"})
        if Stub.fail_ai:
            return self._json(500, {"detail": "boom"})
        if self.headers.get("Authorization") != "Bearer test-key":
            return self._json(401, {"detail": "Invalid or missing API key"})
        Stub.seen.append(body)
        answer = ANSWERS.get(body["query"], {"status": "no_match", "exact_listing_ids": [],
                                             "alternative_listing_ids": [],
                                             "resolved_by": "semantic"})
        return self._json(200, {"query": body["query"], "parsed": {}, "results": [],
                                "alternatives": [], "alt_reason": None, "missing_demand": None,
                                "api_status": None, "api_error": None, "learned": False,
                                "learned_count": 0, "missing_count": 0, **answer})

    def log_message(self, *args):
        pass


@pytest.fixture()
def stub():
    Stub.fail_ai = False
    Stub.seen = []
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Stub)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()


def client(base, key="test-key"):
    return ListingsClient(base, ai_search_url=base, ai_key_provider=lambda: key,
                          ai_timeout=5.0)


def reply(search, text):
    engine = Engine(search=search, composer=Composer(transport=None))
    out = engine.handle_message("test", text)
    return "\n".join(out["replies"]), out


def test_three_buyer_queries_return_real_listing_ids_and_prices(stub):
    for text, listing_id in ((IRON_Q, IRON), (NEW_Q, NEW_IRON), (COPPER_Q, COPPER)):
        text_reply, out = reply(client(stub).search, text)
        row = next(r for r in ROWS if r["id"] == listing_id)
        assert str(int(row["price"])) in text_reply, (text, text_reply)
        assert row["title"].split()[0] in text_reply
        action = out.get("action") or {}
        assert action.get("type") == "search_listings"


def test_the_request_body_is_the_buyers_sentence_plus_published_listings(stub):
    reply(client(stub).search, IRON_Q)
    body = Stub.seen[-1]
    assert body["query"] == IRON_Q
    assert body["top_k"] >= 1
    ids = [row["id"] for row in body["listings"]]
    assert IRON in ids
    assert ROWS[4]["id"] not in ids
    assert set(body["listings"][0]) == {"id", "title", "description", "category", "condition",
                                        "city", "governorate", "specifications", "price",
                                        "availableQuantity", "unit", "status"}


def test_one_message_asks_the_service_once(stub):
    reply(client(stub).search, IRON_Q)
    asked = [body for body in Stub.seen if body["query"] == IRON_Q]
    assert len(asked) == 1, asked        # the relax ladder reuses one answer


def test_exact_matches_are_preferred_over_alternatives(stub):
    text_reply, _ = reply(client(stub).search, NEW_Q)
    assert "لقيت 1 إعلان" in text_reply
    assert "39500" in text_reply
    assert "18500" not in text_reply          # the alternative is not offered as a match


def test_a_query_with_nothing_matching_abstains(stub):
    text_reply, _ = reply(client(stub).search, ABSTAIN)
    assert "مفيش" in text_reply
    assert "18500" not in text_reply and "310000" not in text_reply


def test_a_missing_key_is_not_shown_to_the_buyer(stub):
    with_key, _ = reply(client(stub).search, IRON_Q)
    without_key, _ = reply(client(stub, key=None).search, IRON_Q)
    assert "18500" in with_key
    assert without_key and "مش قادر" not in without_key


def test_the_ai_service_failing_falls_back_to_their_text_search(stub):
    Stub.fail_ai = True
    failed, _ = reply(client(stub).search, IRON_Q)
    Stub.fail_ai = False
    plain, _ = reply(ListingsClient(stub).search, IRON_Q)
    assert failed == plain
    assert "error" not in failed.lower() and "مش قادر" not in failed
