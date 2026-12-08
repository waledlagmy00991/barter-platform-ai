"""Print the exact request and response bodies for the adapter, query by query.

    python scripts/adapter_transcript.py > /downloads/transcript.md

The AI service here is a local stub returning recorded-shape answers, so no key and no
network are involved. Point AI_SEARCH_URL at the live service to record real bodies.
"""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from chatbot.barter_bot.composer import Composer
from chatbot.barter_bot.listings_client import ListingsClient
from chatbot.barter_bot.service import Engine

ROWS = json.loads((Path(__file__).parent.parent / "tests" / "fixtures"
                   / "bikia_listings.json").read_text(encoding="utf-8"))["data"]
BY_ID = {row["id"]: row for row in ROWS}
IRON, NEW_IRON, COPPER = ROWS[0]["id"], ROWS[1]["id"], ROWS[3]["id"]

ANSWERS = {
    "عايز 5 طن خردة حديد تسليح": ([IRON], []),
    "محتاج 10 طن حديد تسليح 16 مم جديد": ([NEW_IRON], [IRON]),
    "عندك 2 طن نحاس أحمر": ([COPPER], []),
    "عايز 5 طن خردة حديد في أسوان": ([], []),
}


class Stub(BaseHTTPRequestHandler):
    log = []

    def _json(self, status, payload):
        body = json.dumps(payload, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):                                   # noqa: N802
        parts = urlsplit(self.path)
        rows = [r for r in ROWS if r["status"] == "PUBLISHED"]
        query = {k: v[0] for k, v in parse_qs(parts.query).items()}
        if query.get("q"):
            rows = [r for r in rows if query["q"] in r["title"]]
        self._json(200, {"success": True, "message": "ok", "data": rows})

    def do_POST(self):                                  # noqa: N802
        length = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(length) or b"{}")
        exact, alternatives = ANSWERS.get(body["query"], ([], []))
        answer = {"status": "ok" if exact else "no_match", "query": body["query"],
                  "parsed": {}, "exact_listing_ids": exact,
                  "alternative_listing_ids": alternatives, "results": [], "alternatives": [],
                  "alt_reason": None, "missing_demand": None, "resolved_by": "semantic",
                  "api_status": None, "api_error": None, "learned": False,
                  "learned_count": 0, "missing_count": 0}
        Stub.log.append((self.path, dict(self.headers), body, answer))
        self._json(200, answer)

    def log_message(self, *args):
        pass


httpd = ThreadingHTTPServer(("127.0.0.1", 0), Stub)
threading.Thread(target=httpd.serve_forever, daemon=True).start()
base = f"http://127.0.0.1:{httpd.server_address[1]}"
client = ListingsClient(base, ai_search_url=base, ai_key_provider=lambda: "redacted-for-transcript")
engine = Engine(search=client.search, composer=Composer(transport=None))

for message in ANSWERS:
    Stub.log.clear()
    out = engine.handle_message("transcript", message)
    print(f"## {message}\n")
    for path, headers, body, answer in Stub.log:
        shown = {**body, "listings": body["listings"][:2]}
        print(f"POST {path}  Authorization: {headers.get('Authorization')}")
        print("request:")
        print("```json")
        print(json.dumps(shown, ensure_ascii=False, indent=1)[:1400])
        print(f"```\n({len(body['listings'])} listings sent, showing 2)\n")
        print("response:")
        print("```json")
        print(json.dumps(answer, ensure_ascii=False, indent=1))
        print("```\n")
    print("bot reply:")
    print("```")
    print("\n".join(out["replies"]))
    print("```\n")
httpd.shutdown()
