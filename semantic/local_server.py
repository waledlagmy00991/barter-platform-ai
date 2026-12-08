"""The AI search service as a plain HTTP server, so the local stack needs no uvicorn.

Same route and same response shape as the deployed service: POST /ai/search.
"""
from __future__ import annotations

import argparse
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from semantic.query_search import search_listings

MAX_BODY = 2_000_000


def make_handler(api_key: str | None = None, embedder=None):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, status: int, payload: dict) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):                                   # noqa: N802
            if self.path.rstrip("/") in ("/health", ""):
                return self._send(200, {"ok": True,
                                        "resolved_by": "local-semantic" if embedder
                                        else "local-lexical"})
            return self._send(404, {"detail": "not found"})

        def do_POST(self):                                  # noqa: N802
            if self.path.rstrip("/") != "/ai/search":
                return self._send(404, {"detail": "not found"})
            if api_key and self.headers.get("Authorization") != "Bearer " + api_key:
                return self._send(401, {"detail": "Invalid or missing API key"})
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                return self._send(400, {"detail": "bad content-length"})
            if length <= 0 or length > MAX_BODY:
                return self._send(413 if length > MAX_BODY else 400,
                                  {"detail": "body size"})
            try:
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                return self._send(400, {"detail": "body must be JSON"})
            query = payload.get("query")
            if not isinstance(query, str) or not query.strip():
                return self._send(422, {"detail": "query is required"})
            top_k = payload.get("top_k", 20)
            if not isinstance(top_k, int) or not 1 <= top_k <= 100:
                return self._send(422, {"detail": "top_k must be 1..100"})
            listings = payload.get("listings") or []
            if not isinstance(listings, list):
                return self._send(422, {"detail": "listings must be a list"})
            return self._send(200, search_listings(query, listings, top_k=top_k,
                                                   embedder=embedder))

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="local AI search service")
    parser.add_argument("--host", default=os.environ.get("AI_SEARCH_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("AI_SEARCH_PORT", "8100")))
    parser.add_argument("--api-key", default=os.environ.get("AI_API_KEY") or None)
    args = parser.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), make_handler(args.api_key))
    print(f"ai-search listening on {args.host}:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
