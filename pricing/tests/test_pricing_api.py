"""Tests for the HTTP wrapper: it must answer, refuse, and reject bad input without crashing."""
import json
import sys
import threading
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import pricing_api  # noqa: E402


@pytest.fixture(scope="module")
def server():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), pricing_api.Handler)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def _post(base, body, path="/check"):
    req = urllib.request.Request(base + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read())


def test_health(server):
    with urllib.request.urlopen(server + "/health") as resp:
        body = json.loads(resp.read())
    assert resp.status == 200 and body["rows"] == 154


def test_check_returns_band(server):
    code, body = _post(server, {"category": "حديد تسليح", "unit": "طن", "price": 39000})
    assert code == 200
    assert body["position"] == "below_published_band"
    assert body["band"]["rows"] >= 2
    assert body["band"]["p10_egp"] <= body["band"]["p90_egp"]


def test_unknown_category_is_a_refusal_not_an_error(server):
    code, body = _post(server, {"category": "يورانيوم", "unit": "طن", "price": 100})
    assert code == 200
    assert body["position"] == "cannot_say"
    assert "not covered" in body["reason"]


def test_missing_field_is_400(server):
    code, body = _post(server, {"category": "أسمنت", "unit": "طن"})
    assert code == 400 and "price" in body["error"]


def test_bad_price_is_400(server):
    code, body = _post(server, {"category": "أسمنت", "unit": "طن", "price": "غالي"})
    assert code == 400


def test_non_json_body_is_400(server):
    req = urllib.request.Request(server + "/check", data=b"not json",
                                 headers={"Content-Type": "application/json"})
    try:
        urllib.request.urlopen(req)
        assert False, "expected 400"
    except urllib.error.HTTPError as err:
        assert err.code == 400


def test_unknown_path_is_404(server):
    code, _ = _post(server, {"category": "أسمنت", "unit": "طن", "price": 3600}, path="/nope")
    assert code == 404
