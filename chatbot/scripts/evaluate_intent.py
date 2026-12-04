import json, pathlib, sys
from collections import Counter, defaultdict
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from barter_bot.intent import IntentClassifier, INTENTS
R = pathlib.Path(__file__).resolve().parent.parent
m = IntentClassifier.load(R / "barter_bot" / "intent_model.json")
te = [json.loads(l) for l in open(R / "data" / "intents_test.jsonl", encoding="utf-8")]
res = {}
for floor in (0.0, 0.4, 0.5, 0.6, 0.7):
    ok = ans = 0
    for r in te:
        p, c = m.predict(r["text"], floor)
        if p != "unknown":
            ans += 1; ok += p == r["intent"]
    res[floor] = (ok / len(te), ans / len(te), ok / ans if ans else 0)
    print(f"floor={floor}: correct/all={ok/len(te):.4f} answered={ans/len(te):.4f} precision_on_answered={res[floor][2]:.4f}")
tp, fp, fn = Counter(), Counter(), Counter(); conf = Counter()
for r in te:
    p = m.predict(r["text"])[0]
    if p == r["intent"]: tp[p] += 1
    else: fp[p] += 1; fn[r["intent"]] += 1; conf[(r["intent"], p)] += 1
f1s = []
print("n_test", len(te))
for i in INTENTS:
    pr = tp[i] / (tp[i] + fp[i]) if tp[i] + fp[i] else 0; rc = tp[i] / (tp[i] + fn[i]) if tp[i] + fn[i] else 0
    f1 = 2 * pr * rc / (pr + rc) if pr + rc else 0; f1s.append(f1)
    print(f"{i:15s} P={pr:.3f} R={rc:.3f} F1={f1:.3f} n={tp[i]+fn[i]}")
print("accuracy", sum(tp.values()) / len(te), "macroF1", sum(f1s) / len(f1s))
print("top confusions", conf.most_common(8))
