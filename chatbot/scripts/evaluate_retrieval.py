import json, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from barter_bot.retrieval import PriceRetriever
R = pathlib.Path(__file__).resolve().parent.parent
ret = PriceRetriever(R / "data" / "prices.csv")
ev = json.load(open(R / "data" / "retrieval_eval.json", encoding="utf-8"))
verbose = "-v" in sys.argv
for split in ("dev", "test", "test_b"):
    cases = ev[split]; ok = 0; stats = {}
    for q, unit, exp, names in cases:
        r = ret.resolve(q, unit)
        good = r.status == exp and (exp != "answer" or (r.item and r.item.name in names))
        ok += good
        s = stats.setdefault(exp, [0, 0]); s[1] += 1; s[0] += good
        if not good and (verbose or split != "dev"):
            print(f"  MISS[{split}] {q!r} unit={unit} expected={exp}{names} got={r.status} {r.item.name if r.item else ''} {r.options[:3]} score={r.score:.2f}")
    print(f"{split}: {ok}/{len(cases)} = {ok/len(cases):.3f}  per-type " + ", ".join(f"{k} {a}/{b}" for k, (a, b) in stats.items()))
