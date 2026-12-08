"""Real model, real service code: build the index from a stub of their API and query it.

    E5_MODEL_DIR=/tmp/e5 python scripts/semantic_smoke.py
"""
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

from semantic.embedder import E5Embedder
from semantic.service import ListingSearchService
from semantic.source import ListingSource

ROWS = [
    ("a1", "خردة حديد تسليح 12 مم", "خردة حديد من مصنع", 18500, "طن", 40, 5, "scrap", "العاشر من رمضان"),
    ("a2", "حديد تسليح 16 مم جديد", "لفات حديد تسليح جديدة", 39500, "طن", 120, 10, "new", "القاهرة"),
    ("a3", "خردة حديد مخلوطة", "خردة حديد متاحة للتحميل", 15000, "طن", 4, 2, "scrap", "العاشر من رمضان"),
    ("a4", "ألومنيوم سكراب", "ألومنيوم سكراب نظيف للبيع", 62000, "طن", 8, 1, "scrap", "الإسكندرية"),
    ("a5", "نحاس أحمر خردة", "أسلاك نحاس أحمر مقطعة", 310000, "طن", 3, 1, "scrap", "العاشر من رمضان"),
    ("a6", "بلاستيك PET مجروش", "بلاستيك مجروش شفاف", 12000, "طن", 20, 5, "new", "القاهرة"),
    ("a7", "حديد زاوية 5 سم", "زوايا حديد مجلفنة", 33000, "طن", 15, 5, "new", "طنطا"),
    ("a8", "خردة حديد من هيكل مصنع", "حديد هيكل مصنع للتفكيك", 17000, "طن", 90, 10, "scrap", "العاشر من رمضان"),
]
PAYLOAD = [{"id": i, "title": t, "description": d, "price": p, "unit": u,
            "availableQuantity": q, "minimumOrderQuantity": m, "condition": c,
            "city": city, "governorate": "الشرقية", "status": "PUBLISHED",
            "salesMethod": "FIXED_PRICE", "category": {"id": "c1", "name": "خامات"},
            "company": {"id": "co", "name": "شركة", "verificationStatus": "VERIFIED"},
            "images": [], "publishedAt": "2026-12-01T09:30:00.000Z"}
           for i, t, d, p, u, q, m, c, city in ROWS]


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):                                   # noqa: N802
        path = urlsplit(self.path).path.rstrip("/")
        if path == "/api/listings":
            body = {"success": True, "message": "ok", "data": PAYLOAD}
        else:
            one = next((r for r in PAYLOAD if r["id"] == path.split("/")[-1]), None)
            body = {"success": True, "data": one} if one else {"success": False}
        raw = json.dumps(body, ensure_ascii=False).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, *args):
        pass


httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
threading.Thread(target=httpd.serve_forever, daemon=True).start()
base = f"http://127.0.0.1:{httpd.server_address[1]}"

service = ListingSearchService(ListingSource(base), E5Embedder(), "/tmp/semantic-smoke-index",
                               lazy_minutes=10 ** 9)
started = time.time()
stats = service.refresh(full=True)
print(f"full rebuild: {stats} in {time.time() - started:.2f}s")

QUERIES = [
    ("عايز حديد خردة تسليح", {"city": "العاشر من رمضان"}),
    ("محتاج ١٠٠ كيلو حديد من مصنع للتحميل", {"min_quantity": 100, "unit": "كجم"}),
    ("عندك نحاس أحمر؟", None),
    ("ألومنيوم سكراب في إسكندرية", None),
    ("بلاستيك مجروش", None),
    ("حديد زوايا", None),
]
for query, filters in QUERIES:
    started = time.time()
    out = service.search(query, filters, top_k=3)
    took = (time.time() - started) * 1000
    print(f"\n{query}  filters={filters}  ({took:.0f} ms)")
    for row in out["results"]:
        print(f"   {row['score']:.3f}  {row['id']}  {row['title']}  {row['price']}/{row['unit']}")
httpd.shutdown()
