"""HTTP service and adapter entry point (standard library only).

Adapter contract (what a platform backend or a Telegram/WhatsApp relay calls):
    handle_message(session_id: str, text: str, button: str | None = None,
                   account: dict | None = None) -> dict
    {"replies": [str], "buttons": [{"id", "label"}], "intent": str|None, "confidence": float|None,
     "action": None | {"type": "create_listing"|"search_listings"|"barter_offer"|"price_reference", ...},
     "state": str}
`action` is the structured result for the backend to act on; the bot itself never publishes anything.
`account` is the signed-in account the message came from: {"user_id", "roles", "company_id",
"token"}. It is optional and only read when present. With it, the bot serves a seller or an owner
too, through the role-scoped action registry; without it the bot is the buyer assistant it was.
The token is used for that call and never stored.

HTTP:  POST /message  {"session_id": "...", "text": "...", "button": "optional id", "account": {...}}   GET /health
Message text is never logged. Sessions live in memory only and expire after SESSION_TTL seconds.
"""
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .dialogue import Bot, Session
from .intent import IntentClassifier
from .retrieval import PriceRetriever

ROOT = Path(__file__).resolve().parent.parent
SESSION_TTL = 1800
MAX_SESSIONS = 5000
MAX_BODY = 8 * 1024
MAX_ID = 128


def _listing_search():
    """The marketplace search the buyer flow calls, or None when no base URL is configured.

    BIKIA_API_URL is the public marketplace API (the bot only reads listings).
    BIKIA_API_TOKEN is optional: the route is public today.
    AI_SERVICE_URL points at our own AI service; when it is set the client asks its
    semantic endpoint first and falls back to the platform's text search silently.
    """
    base = (os.environ.get("BIKIA_API_URL") or "").strip()
    if not base:
        return None
    from .listings_client import ListingsClient

    key_file = (os.environ.get("AI_API_KEY_FILE") or "").strip()

    def _key():
        if not key_file:
            return None
        with open(key_file, encoding="utf-8") as handle:
            return handle.read().strip() or None

    return ListingsClient(
        base,
        token=(os.environ.get("BIKIA_API_TOKEN") or None),
        semantic_url=(os.environ.get("AI_SERVICE_URL") or None),
        ai_search_url=(os.environ.get("AI_SEARCH_URL") or None),
        ai_key_provider=_key if key_file else None,
    ).search


class Engine:
    def __init__(self, prices=None, model=None, search=None, composer=None, actions=None):
        if search is None:
            search = _listing_search()
        if composer is None:
            from .composer import Composer
            composer = Composer.from_env()
        self.bot = Bot(PriceRetriever(prices or ROOT / "data" / "prices.csv"),
                       IntentClassifier.load(model or ROOT / "barter_bot" / "intent_model.json"),
                       search=search, composer=composer)
        self.actions = actions
        self.sessions = {}
        self.lock = threading.Lock()

    def action_flow(self):
        """Built on first use, so a run with no accounts never pays for the registry."""
        if self.actions is None:
            from .actions.flow import ActionFlow
            self.actions = ActionFlow.from_env()
        return self.actions

    def _session(self, sid):
        now = time.time()
        if len(self.sessions) >= MAX_SESSIONS:
            for k in [k for k, v in self.sessions.items() if now - v.touched > SESSION_TTL]:
                del self.sessions[k]
            if len(self.sessions) >= MAX_SESSIONS:
                oldest = min(self.sessions, key=lambda k: self.sessions[k].touched)
                del self.sessions[oldest]
        s = self.sessions.get(sid)
        if s is None or now - s.touched > SESSION_TTL:
            s = self.sessions[sid] = Session()
        return s

    def handle_message(self, session_id, text, button=None, account=None):
        if not isinstance(session_id, str) or not session_id or len(session_id) > MAX_ID:
            raise ValueError("session_id must be a non-empty string up to 128 chars")
        if not isinstance(text, str) or (button is not None and not isinstance(button, str)):
            raise ValueError("text and button must be strings")
        if account is not None:
            from .actions.registry import Account
            actor = Account.from_dict(account) if isinstance(account, dict) else account
            with self.lock:
                answered = self.action_flow().handle(actor, session_id, text, button)
            if answered is not None:
                return answered
        with self.lock:
            return self.bot.handle(self._session(session_id), text, button).to_dict()


def make_handler(engine):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):          # no access log: bodies and ids stay out of logs
            pass

        def _send(self, code, obj):
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self._send(200, {"status": "ok"}) if self.path == "/health" else self._send(404, {"error": "not found"})

        def do_POST(self):
            if self.path != "/message":
                return self._send(404, {"error": "not found"})
            try:
                n = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                return self._send(400, {"error": "bad content-length"})
            if n <= 0 or n > MAX_BODY:
                return self._send(413 if n > MAX_BODY else 400, {"error": "body size"})
            try:
                data = json.loads(self.rfile.read(n).decode("utf-8"))
                if not isinstance(data, dict):
                    raise ValueError("body must be an object")
                out = engine.handle_message(data.get("session_id"), data.get("text", ""),
                                           data.get("button"), data.get("account"))
            except (ValueError, UnicodeDecodeError) as e:
                return self._send(400, {"error": str(e)[:200]})
            self._send(200, out)
    return H


def main():
    host = os.environ.get("BARTER_BOT_HOST", "127.0.0.1")
    port = int(os.environ.get("BARTER_BOT_PORT", "8080"))
    srv = ThreadingHTTPServer((host, port), make_handler(Engine()))
    print(f"barter-bot listening on {host}:{port}")
    srv.serve_forever()


if __name__ == "__main__":
    main()
