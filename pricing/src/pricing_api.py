"""pricing_api.py — a dependency-free HTTP wrapper around PriceEngine.

The backend needs one call: POST a listing slice, get a neutral position back.
Using the standard library keeps the container small and means the endpoint runs
anywhere Python runs, with no web framework to install or pin.

    python3 src/pricing_api.py --port 8080
    curl -s localhost:8080/check -d '{"category":"حديد تسليح","unit":"طن","price":39000}'

Responses are always JSON. Refusals return 200 with position="cannot_say" and a
reason, because a refusal is an answer, not a server error. Malformed input returns
400 with a reason.
"""
from __future__ import annotations

import argparse
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from price_engine import PriceEngine  # noqa: E402

DATA = Path(__file__).resolve().parent.parent / "data" / "prices.csv"
ENGINE: PriceEngine | None = None

REQUIRED = ("category", "unit", "price")


def get_engine() -> PriceEngine:
    global ENGINE
    if ENGINE is None:
        ENGINE = PriceEngine.from_csv(DATA)
    return ENGINE


def handle_check(payload: dict) -> tuple[int, dict]:
    missing = [k for k in REQUIRED if k not in payload]
    if missing:
        return 400, {"error": f"missing fields: {', '.join(missing)}"}
    try:
        price = float(payload["price"])
    except (TypeError, ValueError):
        return 400, {"error": "price must be a number"}
    verdict = get_engine().check(
        category=str(payload["category"]),
        unit=str(payload["unit"]),
        price=price,
        item=payload.get("item"),
        tier=payload.get("tier"),
        tax=payload.get("tax"),
        condition=payload.get("condition", "new"),
    )
    body = {
        "position": verdict.position or "cannot_say",
        "reason": verdict.reason,
        "price": verdict.price,
    }
    if verdict.estimate is not None:
        body["band"] = {
            "p10_egp": verdict.estimate.p10,
            "median_egp": verdict.estimate.level,
            "p90_egp": verdict.estimate.p90,
            "rows": verdict.estimate.n_rows,
            "sources": verdict.estimate.sources,
            "validated_out_of_source": verdict.estimate.validated_out_of_source,
            "basis": verdict.estimate.basis,
        }
    return 200, body


class Handler(BaseHTTPRequestHandler):
    server_version = "barter-pricing/1.0"

    def _send(self, code: int, body: dict) -> None:
        raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/health":
            self._send(200, {"status": "ok", "rows": len(get_engine().rows)})
        else:
            self._send(404, {"error": "unknown path"})

    def do_POST(self) -> None:  # noqa: N802
        if self.path not in ("/check", "/"):
            self._send(404, {"error": "unknown path"})
            return
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0 or length > 100_000:
            self._send(400, {"error": "empty or oversized body"})
            return
        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            self._send(400, {"error": "body must be UTF-8 JSON"})
            return
        if not isinstance(payload, dict):
            self._send(400, {"error": "body must be a JSON object"})
            return
        code, body = handle_check(payload)
        self._send(code, body)

    def log_message(self, fmt, *args):  # keep stdout clean
        return


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--host", default="127.0.0.1")
    args = ap.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"pricing api on http://{args.host}:{args.port}  (rows={len(get_engine().rows)})")
    server.serve_forever()


if __name__ == "__main__":
    main()
