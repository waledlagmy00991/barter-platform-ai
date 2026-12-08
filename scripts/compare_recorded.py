"""Before and after, case by case: the recorded live answer against the fixed local search.

    python scripts/compare_recorded.py

"before" is the response the deployed service actually returned. "after" is the same
request payload run through semantic/query_search.py with the two fixes: the search only
sees the listings in the request, and a stated size is a hard filter.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from semantic.query_search import search_listings

FIXTURE = Path(__file__).parent.parent / "tests" / "fixtures" / "ai_search_recorded.json"


def main() -> None:
    for case in json.loads(FIXTURE.read_text(encoding="utf-8")):
        own = {str(row["id"]) for row in case["listings"]}
        recorded = case["recorded_response"]
        before = [str(i) for i in recorded.get("exact_listing_ids") or []]
        leaked = [i for i in before if i not in own]
        after = search_listings(case["query"], case["listings"], top_k=case["top_k"])
        print(f"case {case['case']}: {case['query']}")
        print(f"  payload ids: {sorted(own)}")
        print(f"  before ({recorded.get('status')}): exact={before}")
        if leaked:
            print(f"    leaked ids that were never in the payload: {leaked}")
        print(f"  after  ({after['status']}): exact={after['exact_listing_ids']}"
              f"  alternatives={after['alternative_listing_ids'][:3]}"
              f"  reason={after['alt_reason']}")
        print()


if __name__ == "__main__":
    main()
