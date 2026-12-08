"""A stand-in for their listing API, for testing the bot before their backend is up.

Serves GET /api/listings and GET /api/listings/:id from the recorded payloads, in their
serializer shape. This is not their code: it exists only so the bot has something to read.
"""
from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

ROOT = Path(__file__).resolve().parent.parent
RECORDED = json.loads((ROOT / "tests" / "fixtures" / "ai_search_recorded.json")
                      .read_text(encoding="utf-8"))


def to_serializer(row: dict) -> dict:
    """The AI payload shape back to what their serializer emits."""
    specifications = row.get("specifications") if isinstance(row.get("specifications"), dict) else {}
    return {
        "id": row["id"], "title": row.get("title", ""), "description": row.get("description", ""),
        "type": "fixed", "status": row.get("status", "PUBLISHED"), "salesMethod": "FIXED_PRICE",
        "price": row.get("price"), "quantity": row.get("availableQuantity"),
        "totalQuantity": row.get("availableQuantity"),
        "availableQuantity": row.get("availableQuantity"),
        "minimumOrder": 1, "minimumOrderQuantity": 1,
        "unit": {"ton": "طن", "kg": "كجم"}.get(str(row.get("unit") or "").lower(), row.get("unit")),
        "condition": row.get("condition"),
        "specifications": specifications,
        "specification": ", ".join(f"{k}: {v}" for k, v in specifications.items()),
        "governorate": row.get("governorate"), "country": row.get("governorate"),
        "city": row.get("city"), "location": f"{row.get('city')}, {row.get('governorate')}",
        "categoryId": "c1", "category": {"id": "c1", "name": row.get("category")},
        "companyId": "co1",
        "company": {"id": "co1", "name": "شركة تجريبية", "verificationStatus": "VERIFIED"},
        "media": [], "images": [], "videos": [],
        "createdAt": "2026-12-01T09:00:00.000Z", "updatedAt": "2026-12-01T09:00:00.000Z",
        "publishedAt": "2026-12-01T09:00:00.000Z",
    }


ROWS = [to_serializer(row) for case in RECORDED for row in case["listings"]]
BY_ID = {row["id"]: row for row in ROWS}


class Handler(BaseHTTPRequestHandler):
    def _json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):                                       # noqa: N802
        parts = urlsplit(self.path)
        if parts.path.rstrip("/") == "/api/listings":
            query = {k: v[0] for k, v in parse_qs(parts.query).items()}
            rows = [row for row in ROWS if row["status"] == "PUBLISHED"]
            if query.get("q"):
                rows = [row for row in rows if query["q"] in row["title"]]
            return self._json(200, {"success": True, "message": "ok", "data": rows})
        listing_id = parts.path.rstrip("/").split("/")[-1]
        if listing_id in BY_ID:
            return self._json(200, {"success": True, "data": BY_ID[listing_id]})
        return self._json(404, {"success": False, "message": "Listing not found"})

    def log_message(self, *args):
        pass


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=5000)
    args = parser.parse_args()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"stand-in listing API on http://127.0.0.1:{args.port} "
          f"({len(ROWS)} rows from the recorded payloads)", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
