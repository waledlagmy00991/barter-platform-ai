"""End to end: the bot's buyer flow against a local server that serves bikia-mern's exact payload.

The payload below is the shape of getMarketplaceListingsService on bikia-mern
({success, message, data:[...]} with serializer fields), so this exercises the same
parsing the live route returns. No network, no database.
"""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

from chatbot.barter_bot.listings_client import ListingsClient
from chatbot.barter_bot.service import Engine

LISTINGS = [
    {
        "id": "a1", "title": "خردة حديد تسليح 12 مم", "description": "خردة حديد من مصنع في العاشر من رمضان",
        "type": "fixed", "status": "PUBLISHED", "salesMethod": "FIXED_PRICE",
        "price": 18500, "unit": "طن", "availableQuantity": 40, "minimumOrderQuantity": 5,
        "condition": "scrap", "governorate": "الشرقية", "city": "العاشر من رمضان",
        "publishedAt": "2026-12-01T09:30:00.000Z",
        "category": {"id": "c1", "name": "حديد تسليح"}, "company": {"id": "co1", "name": "النور للمعادن", "verificationStatus": "VERIFIED"},
        "images": ["https://cdn.example.com/a.jpg"],
    },
    {
        "id": "a2", "title": "حديد تسليح 16 مم جديد", "description": "لفات حديد تسليح جديدة",
        "type": "fixed", "status": "PUBLISHED", "salesMethod": "FIXED_PRICE",
        "price": 39500, "unit": "طن", "availableQuantity": 120, "minimumOrderQuantity": 10,
        "condition": "new", "governorate": "القاهرة", "city": "القاهرة",
        "publishedAt": "2026-12-02T10:00:00.000Z",
        "category": {"id": "c1", "name": "حديد تسليح"}, "company": {"id": "co2", "name": "عز للصلب", "verificationStatus": "VERIFIED"},
        "images": ["https://cdn.example.com/b.jpg"],
    },
    {
        "id": "a3", "title": "خردة حديد مخلوطة", "description": "خردة حديد متاحة للتحميل",
        "type": "fixed", "status": "PUBLISHED", "salesMethod": "FIXED_PRICE",
        "price": 15000, "unit": "طن", "availableQuantity": 4, "minimumOrderQuantity": 2,
        "condition": "scrap", "governorate": "الشرقية", "city": "العاشر من رمضان",
        "publishedAt": "2026-12-03T08:00:00.000Z",
        "category": {"id": "c1", "name": "حديد تسليح"}, "company": {"id": "co3", "name": "مصنع الشرق", "verificationStatus": "PENDING"},
        "images": [],
    },
]


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):                       # noqa: N802
        parts = urlsplit(self.path)
        query = {k: v[0] for k, v in parse_qs(parts.query).items()}
        rows = LISTINGS
        q = query.get("q", "")
        if q:
            rows = [r for r in rows if q in r["title"] or q in r["description"]]
        if query.get("city"):
            rows = [r for r in rows if query["city"] in r["city"]]
        if query.get("condition"):
            rows = [r for r in rows if r["condition"] == query["condition"]]
        if query.get("maxPrice"):
            rows = [r for r in rows if r["price"] <= float(query["maxPrice"])]
        body = json.dumps({"success": True, "message": "Listings fetched successfully", "data": rows},
                          ensure_ascii=False).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(body)
        Handler.last_query = query

    def log_message(self, *args):
        pass


server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
threading.Thread(target=server.serve_forever, daemon=True).start()
base = f"http://127.0.0.1:{server.server_address[1]}"

client = ListingsClient(base)
engine = Engine(search=client.search)

SCRIPTS = {
    "his example": ["عايز ١٠٠ كيلو حديد", "تسليح"],
    "one sentence, all slots": ["محتاج 5 طن حديد خردة من العاشر من رمضان وميزانيتي 40 ألف جنيه"],
    "nothing that big in stock": ["محتاج 50 طن حديد خردة في أسوان"],
}

for name, turns in SCRIPTS.items():
    print("=" * 70)
    print(name)
    for i, text in enumerate(turns):
        reply = engine.handle_message(name, text)
        print(f"  user: {text}")
        for line in reply["replies"]:
            print(f"  bot : {line}")
        if reply.get("buttons"):
            print(f"  btns: {[b['label'] for b in reply['buttons']]}")
        if reply.get("action"):
            print(f"  act : {reply['action']}")
        print(f"  last query sent: {getattr(Handler, 'last_query', None) if i else '-'}")

server.shutdown()
