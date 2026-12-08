"""The adapter: their serializer in, the AI service's Listing shape out, its ids back."""
import json
from pathlib import Path

import pytest

from chatbot.barter_bot.ai_search import (AiSearchClient, map_listing, ordered_rows,
                                          published_only)

FIXTURE = Path(__file__).parent / "fixtures" / "bikia_listings.json"
ROWS = json.loads(FIXTURE.read_text(encoding="utf-8"))["data"]
PUBLISHED = [row for row in ROWS if row["status"] == "PUBLISHED"]

# The service's own Listing schema, read from the live /openapi.json.
SERVICE_KEYS = {"id", "title", "description", "category", "condition", "city",
                "governorate", "specifications", "price", "availableQuantity", "unit",
                "status"}


def test_mapping_matches_the_service_schema():
    mapped = map_listing(ROWS[0])
    assert set(mapped) == SERVICE_KEYS
    assert mapped["id"] == ROWS[0]["id"]
    assert mapped["price"] == 18500.0
    assert mapped["availableQuantity"] == 40.0
    assert mapped["unit"] == "طن"
    assert mapped["condition"] == "scrap"
    assert mapped["category"] == "حديد تسليح"
    assert mapped["status"] == "PUBLISHED"


def test_mapping_reads_the_flat_specification_text():
    assert map_listing(ROWS[0])["specifications"] == "diameter: 12 mm"


def test_a_row_without_an_id_is_dropped():
    assert map_listing({"title": "بلا هوية"}) is None


def test_only_published_rows_are_sent():
    kept = published_only(ROWS)
    assert len(kept) == 4
    assert all(row["status"] == "PUBLISHED" for row in kept)
    assert ROWS[4]["id"] not in [row["id"] for row in kept]


def test_a_row_with_no_status_is_kept():
    assert published_only([{"id": "x"}]) == [{"id": "x"}]


def test_payload_carries_the_buyers_sentence_and_top_k():
    payload = AiSearchClient("http://ai.test", top_k=7).payload("عايز خردة حديد", ROWS)
    assert payload["query"] == "عايز خردة حديد"
    assert payload["top_k"] == 7
    assert len(payload["listings"]) == 4
    assert payload["listings"][0]["id"] == ROWS[0]["id"]


def test_top_k_and_listing_count_are_bounded():
    client = AiSearchClient("http://ai.test", top_k=500, max_listings=2)
    payload = client.payload("حديد", ROWS)
    assert payload["top_k"] == 100          # the service rejects more
    assert len(payload["listings"]) == 2


def test_ordered_rows_puts_exact_before_alternatives_without_duplicates():
    response = {"exact_listing_ids": [ROWS[1]["id"]],
                "alternative_listing_ids": [ROWS[0]["id"], ROWS[1]["id"], "unknown-id"]}
    ordered = ordered_rows(response, ROWS)
    assert [row["id"] for row in ordered] == [ROWS[1]["id"], ROWS[0]["id"]]


def test_the_key_is_passed_per_call_and_never_stored():
    seen = {}

    def post(url, payload, headers, timeout):
        seen["url"] = url
        seen["headers"] = headers
        return 200, json.dumps({"status": "ok", "exact_listing_ids": [ROWS[0]["id"]],
                                "alternative_listing_ids": []}).encode()

    client = AiSearchClient("http://ai.test", post=post)
    answer = client.search("خردة حديد", ROWS, api_key="secret-value")
    assert answer["exact_listing_ids"] == [ROWS[0]["id"]]
    assert seen["url"].endswith("/ai/search")
    assert seen["headers"]["Authorization"] == "Bearer secret-value"
    assert not hasattr(client, "api_key")
    client.search("خردة حديد", ROWS)                     # no key this time
    assert "Authorization" not in seen["headers"]


def test_a_failed_call_returns_none_instead_of_raising():
    def boom(url, payload, headers, timeout):
        raise OSError("connection refused")

    assert AiSearchClient("http://ai.test", post=boom).search("حديد", ROWS) is None
    assert AiSearchClient("http://ai.test",
                          post=lambda *a: (401, b'{"detail":"Invalid or missing API key"}')
                          ).search("حديد", ROWS) is None
    assert AiSearchClient("http://ai.test",
                          post=lambda *a: (200, b"not json")).search("حديد", ROWS) is None


def test_no_listings_means_no_call():
    called = []
    client = AiSearchClient("http://ai.test", post=lambda *a: called.append(1) or (200, b"{}"))
    assert client.search("حديد", [{"id": "x", "status": "PAUSED"}]) is None
    assert called == []
