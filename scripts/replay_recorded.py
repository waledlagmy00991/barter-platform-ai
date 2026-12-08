"""Replay recorded /ai/search bodies through the real bot flow, with no network at all.

    python scripts/replay_recorded.py tests/fixtures/ai_search_recorded.json

The file is a list of entries: {"query": <the buyer's message>, "response": <the service's
exact JSON body>, "listings": <the listing rows that were sent, optional>}. When "listings"
is absent the fixture of their contract is used. For each entry the script prints the reply
and checks that every id the service returned appears in the bot's own search result.
"""
import json
import sys
from pathlib import Path

from chatbot.barter_bot.ai_search import ordered_rows
from chatbot.barter_bot.composer import Composer
from chatbot.barter_bot.listings_client import ListingsClient, normalize_listing
from chatbot.barter_bot.service import Engine

ROOT = Path(__file__).parent.parent
FIXTURE = ROOT / "tests" / "fixtures" / "bikia_listings.json"


def load_rows(entry) -> list[dict]:
    if entry.get("listings"):
        return entry["listings"]
    return json.loads(FIXTURE.read_text(encoding="utf-8"))["data"]


def main(path: str) -> int:
    entries = json.loads(Path(path).read_text(encoding="utf-8"))
    failures = 0
    for entry in entries:
        rows = load_rows(entry)
        response = entry["response"]
        ordered = ordered_rows(response, rows)
        engine = Engine(search=lambda action, ordered=ordered: _result(action, ordered),
                        composer=Composer(transport=None))
        out = engine.handle_message("replay", entry["query"])
        reply = "\n".join(out["replies"])
        print(f"## {entry['query']}")
        print(f"   service status: {response.get('status')}  exact: "
              f"{len(response.get('exact_listing_ids') or [])}  alternatives: "
              f"{len(response.get('alternative_listing_ids') or [])}")
        print(f"   bot reply: {reply}")
        expected = [str(i) for i in (response.get("exact_listing_ids") or [])]
        missing = [i for i in expected if i not in {row["id"] for row in ordered}]
        if missing:
            failures += 1
            print(f"   MISMATCH: ids the service returned but the bot cannot show: {missing}")
        print()
    return 1 if failures else 0


def _result(action, ordered):
    """The bot's own SearchResult, built from the replayed rows."""
    from chatbot.barter_bot.listings_client import SearchResult

    rows = [normalize_listing(row, None) for row in ordered]
    if not rows:
        return SearchResult(status="empty", query={}, detail="nothing matched")
    return SearchResult(status="ok", listings=rows, query={})


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        raise SystemExit(2)
    raise SystemExit(main(sys.argv[1]))
