"""The service route: ranked listings, and a clear refusal when it is not configured."""
import pytest
from fastapi.testclient import TestClient

import integration.api as api
from semantic.service import ListingSearchService
from tests.fake_semantic import FakeEmbedder, FakeSource, row


@pytest.fixture()
def client(tmp_path, monkeypatch):
    service = ListingSearchService(source=FakeSource([row("a1", "خردة حديد تسليح", 18500.0)]),
                                   embedder=FakeEmbedder(), index_dir=tmp_path,
                                   lazy_minutes=10 ** 9)
    service.refresh(full=True)
    monkeypatch.setattr(api, "_SEMANTIC", service)
    return TestClient(api.app)


def test_search_returns_ranked_rows(client):
    response = client.post("/ai/listing-search",
                           json={"query": "خردة حديد", "top_k": 5,
                                 "filters": {"city": "العاشر من رمضان"}})
    assert response.status_code == 200
    body = response.json()
    assert body["count"] == 1
    assert body["results"][0]["id"] == "a1"
    assert body["results"][0]["price"] == 18500.0
    assert body["results"][0]["availableQuantity"] == 40.0


def test_unconfigured_service_refuses_cleanly(monkeypatch):
    monkeypatch.setattr(api, "_semantic", lambda: None)
    response = TestClient(api.app).post("/ai/listing-search", json={"query": "حديد"})
    assert response.status_code == 503


def test_bad_requests_are_rejected(client):
    assert client.post("/ai/listing-search", json={"query": ""}).status_code == 422
    assert client.post("/ai/listing-search",
                       json={"query": "حديد", "top_k": 99}).status_code == 422
    assert client.post("/ai/listing-search",
                       json={"query": "حديد", "unexpected": 1}).status_code == 422
    assert client.post("/ai/listing-search",
                       json={"query": "حديد", "filters": {"max_price": -5}}).status_code == 422


def test_refresh_route_rebuilds_the_index(client):
    body = client.post("/ai/listing-index/refresh").json()
    assert body["count"] == 1
